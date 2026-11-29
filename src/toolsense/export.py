"""Merge the chosen adapter and export GGUF files (M7.1, on Kaggle only)::

    !python -m toolsense.export --config configs/release.yaml --commit $COMMIT [--smoke]

Steps, each a plain command so a failure says exactly where it stopped:

0. Fetch the llama.cpp binaries and build the converter's venv (fast failures first).
1. Merge the LoRA adapter into Phi-4-mini in fp16 with transformers + PEFT (no Unsloth,
   which avoids the in-process state problem of D-034).
2. Convert the merged model to an f16 GGUF with llama.cpp's converter at a pinned commit, in
   its own virtual environment (the converter pins its own transformers version).
3. Quantize to Q4_K_M and Q8_0 with the prebuilt llama.cpp binary (sha256-checked).
4. Upload the GGUF files to the owner's private model repo.
5. Sanity check: serve the Q4_K_M file with ``llama-server`` on the CPU and answer dev
   examples, without and with the API's JSON-schema constraint, counting valid JSON,
   garbled names and exact matches.
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from collections.abc import Sequence
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from pydantic import Field

from toolsense.config import StrictModel, load_config
from toolsense.data.load import sha256_of
from toolsense.diagnose import corruption_report
from toolsense.eval_config import EvalConfig, ModelSpec
from toolsense.generate import load_examples
from toolsense.hub import owner_repo, upload_model_files
from toolsense.prompting import ChatTokenizer, example_messages, render_prompt
from toolsense.serve import output_schema

logger = logging.getLogger(__name__)

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
MIN_FREE_GB = 30  # base cache, merged model, f16 GGUF and quantized files at the peak


class LlamaCpp(StrictModel):
    commit: str = Field(min_length=40, max_length=40)
    binary_url: str
    binary_sha256: str = Field(min_length=64, max_length=64)


class Sanity(StrictModel):
    examples: int = Field(gt=0)
    smoke_examples: int = Field(gt=0)
    server_port: int = Field(gt=1024)
    max_calls: int = Field(gt=0)
    threads: int = Field(gt=0)


class ReleaseSmoke(StrictModel):
    quantizations: list[str]
    repo_suffix: str


class ReleaseConfig(StrictModel):
    eval_config: Path
    adapter: str
    gguf_repo: str
    quantizations: list[str]
    work_dir: Path
    llama_cpp: LlamaCpp
    sanity: Sanity
    smoke: ReleaseSmoke


class ChecksumError(RuntimeError):
    """A downloaded file doesn't match its pinned sha256."""


def gguf_name(quant: str) -> str:
    return f"toolsense-phi4mini-{quant}.gguf"


def find_binary(root: Path, name: str) -> Path:
    """The extracted llama.cpp binary called ``name`` (archives nest it in a folder)."""
    hits = sorted(p for p in root.rglob(name) if p.is_file())
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def _sh(cmd: Sequence[str | Path], env: dict[str, str] | None = None) -> None:
    logger.info("$ %s", " ".join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check=True, env=env)


BASE_FILES = [  # the base model's own config and tokenizer files, as llama.cpp expects them
    "config.json",
    "generation_config.json",
    "tokenizer*",
    "special_tokens_map.json",
    "*.jinja",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
]


def merge_adapter(adapter: ModelSpec, base: ModelSpec, out_dir: Path) -> Path:
    """Merge the adapter into the fp16 base and save it next to the base's original config
    and tokenizer files (transformers 5 may save them in a form the converter doesn't read)."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        base.repo_id, revision=base.revision, dtype=torch.float16, device_map={"": 0}
    )
    model = PeftModel.from_pretrained(
        model, owner_repo(adapter.repo_id), revision=adapter.revision
    ).merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    del model
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    originals = Path(
        snapshot_download(base.repo_id, revision=base.revision, allow_patterns=BASE_FILES)
    )
    copy_base_files(originals, out_dir)
    return out_dir


def copy_base_files(snapshot: Path, out_dir: Path) -> list[str]:
    """Copy only the BASE_FILES patterns from the base model's snapshot folder.

    The snapshot folder also holds the base weights (downloaded when the model was loaded),
    so copying everything would overwrite the merged weights with the untrained ones: the
    first export (M7) did exactly that, and its GGUF files were the base model.
    """
    copied = []
    for f in sorted(snapshot.iterdir()):
        is_weights = f.suffix in {".safetensors", ".bin", ".pt"} or "index.json" in f.name
        if f.is_file() and not is_weights and any(fnmatch(f.name, pat) for pat in BASE_FILES):
            shutil.copy(f, out_dir / f.name)
            copied.append(f.name)
    return copied


def fetch_archive(url: str, sha256: str, target: Path) -> Path:
    """Download a .tar.gz, check its sha256 and extract it into ``target``."""
    target.mkdir(parents=True, exist_ok=True)
    archive = target.parent / (target.name + ".tar.gz")
    urllib.request.urlretrieve(url, archive)
    if sha256_of(archive) != sha256:
        raise ChecksumError(f"{url} does not match its pinned sha256")
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    archive.unlink()
    return target


def fetch_binaries(cfg: LlamaCpp, work: Path) -> Path:
    """Download and check the prebuilt llama.cpp binaries; return the folder holding them."""
    target = fetch_archive(cfg.binary_url, cfg.binary_sha256, work / "llama-bin")
    return find_binary(target, "llama-quantize").parent


def checkout_llama_cpp(cfg: LlamaCpp, work: Path) -> Path:
    """llama.cpp's source at the pinned commit (fetched once per work folder)."""
    src = work / "llama.cpp"
    if (src / "convert_hf_to_gguf.py").is_file():
        return src
    src.mkdir(parents=True, exist_ok=True)
    _sh(["git", "-C", src, "init", "-q"])
    _sh(["git", "-C", src, "fetch", "-q", "--depth", "1", LLAMA_CPP_REPO, cfg.commit])
    _sh(["git", "-C", src, "checkout", "-q", "FETCH_HEAD"])
    return src


def converter_python(cfg: LlamaCpp, work: Path) -> tuple[Path, Path]:
    """Check out llama.cpp at the pinned commit and build a venv for its converter."""
    src = checkout_llama_cpp(cfg, work)
    venv = work / "convert-venv"
    if (venv / "bin" / "python").is_file():
        return venv / "bin" / "python", src / "convert_hf_to_gguf.py"
    # --without-pip plus `pip --python` works even where the venv module lacks ensurepip.
    _sh([sys.executable, "-m", "venv", "--without-pip", venv])
    py = venv / "bin" / "python"
    reqs = src / "requirements" / "requirements-convert_hf_to_gguf.txt"
    pip: list[str | Path] = [sys.executable, "-m", "pip", "--python", py, "install", "-q"]
    _sh([*pip, "-r", reqs])
    _sh([*pip, src / "gguf-py"])
    return py, src / "convert_hf_to_gguf.py"


def _post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        result: dict[str, Any] = json.load(r)
        return result


def sanity_check(
    bin_dir: Path,
    gguf: Path,
    prompts: list[str],
    schemas: list[dict[str, Any]],
    cfg: Sanity,
    max_new_tokens: int,
    log: Path,
) -> dict[str, tuple[list[str], list[float]]]:
    """Answer each prompt with one llama-server (CPU, greedy), first unconstrained and then
    constrained by its JSON schema (as the API does); return outputs and latencies of each."""
    env = {**os.environ, "LD_LIBRARY_PATH": str(bin_dir)}
    cmd = [str(bin_dir / "llama-server"), "-m", str(gguf), "-c", "2048", "-np", "1"]
    cmd += ["-t", str(cfg.threads), "--host", "127.0.0.1", "--port", str(cfg.server_port)]
    base = f"http://127.0.0.1:{cfg.server_port}"
    results: dict[str, tuple[list[str], list[float]]] = {"free": ([], []), "constrained": ([], [])}
    with log.open("w") as log_file:
        server = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited: {log.read_text()[-2000:]}")
                try:
                    with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("llama-server did not become healthy in 3 minutes")
            for prompt, schema in zip(prompts, schemas, strict=True):
                for mode in ("free", "constrained"):
                    payload: dict[str, Any] = {
                        "prompt": prompt,
                        "n_predict": max_new_tokens,
                        "temperature": 0.0,
                        "cache_prompt": True,  # the second pass reuses the prompt's cache
                    }
                    if mode == "constrained":
                        payload["json_schema"] = schema
                    t0 = time.perf_counter()
                    reply = _post(f"{base}/completion", payload, timeout=300)
                    results[mode][1].append(time.perf_counter() - t0)
                    results[mode][0].append(str(reply.get("content", "")).strip())
        except Exception:
            logger.error("llama-server log tail:\n%s", log.read_text()[-3000:])
            raise
        finally:
            server.terminate()
            server.wait(timeout=30)
    return results


def run(config_path: str | Path, smoke: bool, git_commit: str, out_dir: Path) -> dict[str, Any]:
    cfg = load_config(config_path, ReleaseConfig)
    ecfg = load_config(cfg.eval_config, EvalConfig)
    adapter, base = ecfg.models[cfg.adapter], ecfg.models["phi4mini_base"]
    if not adapter.adapter:
        raise ValueError(f"{cfg.adapter} is not an adapter in {cfg.eval_config}")
    quants = cfg.smoke.quantizations if smoke else cfg.quantizations
    work = cfg.work_dir
    work.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(work).free / 1e9
    if free_gb < MIN_FREE_GB:
        raise RuntimeError(f"only {free_gb:.0f} GB free in {work}; the export needs {MIN_FREE_GB}")
    t0 = time.time()
    # Cheap steps first, so a download or pip failure stops the run within a minute or two.
    bin_dir = fetch_binaries(cfg.llama_cpp, work)
    py, convert = converter_python(cfg.llama_cpp, work)
    merged = merge_adapter(adapter, base, work / "merged")
    f16 = work / gguf_name("F16")
    _sh([py, convert, merged, "--outfile", f16, "--outtype", "f16"])
    shutil.rmtree(merged)  # free about 8 GB before quantizing
    env = {**os.environ, "LD_LIBRARY_PATH": str(bin_dir)}
    files = []
    for quant in quants:
        target = work / gguf_name(quant)
        _sh([bin_dir / "llama-quantize", f16, target, quant], env=env)
        files.append(target)
    f16.unlink()
    # Upload before the sanity check, so a server problem can't lose the finished files.
    repo = cfg.gguf_repo + (cfg.smoke.repo_suffix if smoke else "")
    repo_id = upload_model_files(
        files, repo, f"GGUF of {cfg.adapter}@{adapter.revision[:7]} (toolsense {git_commit[:7]})"
    )
    logger.info("uploaded %s to %s", [f.name for f in files], repo_id)
    from huggingface_hub import HfApi

    hub_revision = HfApi().model_info(repo_id).sha  # the commit the study and the app pin

    from transformers import AutoTokenizer

    tok: ChatTokenizer = AutoTokenizer.from_pretrained(base.repo_id, revision=base.revision)
    n = cfg.sanity.smoke_examples if smoke else cfg.sanity.examples
    dev = load_examples("dev", ecfg, Path("/kaggle/working/data"))[:n]
    prompts = [render_prompt(example_messages(ex), tok) for ex in dev]
    schemas = [output_schema(ex.tools, cfg.sanity.max_calls) for ex in dev]
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf = work / gguf_name("Q4_K_M")
    max_new = ecfg.generation.max_new_tokens
    log = out_dir / "llama-server.log"
    passes = sanity_check(bin_dir, gguf, prompts, schemas, cfg.sanity, max_new, log)
    outputs, latencies = passes["free"]
    c_outputs, c_latencies = passes["constrained"]
    summary = {
        "smoke": smoke,
        "commit": git_commit,
        "adapter": cfg.adapter,
        "adapter_revision": adapter.revision,
        "files": {f.name: {"bytes": f.stat().st_size, "sha256": sha256_of(f)} for f in files},
        "hub_repo": repo_id,
        "hub_revision": hub_revision,
        "sanity_q4_k_m": {
            **corruption_report(dev, outputs),
            "refusal_examples": sum(not ex.target_calls for ex in dev),
            "mean_latency_s": round(sum(latencies) / len(latencies), 2),
            "hardware": f"Kaggle CPU, {cfg.sanity.threads} threads, llama-server",
        },
        "sanity_q4_k_m_constrained": {
            **corruption_report(dev, c_outputs),
            "mean_latency_s": round(sum(c_latencies) / len(c_latencies), 2),
        },
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out_dir / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / "sanity_outputs.jsonl").open("w") as f:
        for ex, o, s, co in zip(dev, outputs, latencies, c_outputs, strict=True):
            f.write(json.dumps({"id": ex.id, "output": o, "latency_s": s, "constrained": co}))
            f.write("\n")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/release.yaml")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/outputs"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    summary = run(args.config, args.smoke, args.commit, args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
