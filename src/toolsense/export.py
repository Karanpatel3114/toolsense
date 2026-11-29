"""Merge the chosen adapter and export GGUF files (M7.1, on Kaggle only)::

    !python -m toolsense.export --config configs/release.yaml --commit $COMMIT [--smoke]

Steps, each a plain command so a failure says exactly where it stopped:

1. Merge the LoRA adapter into Phi-4-mini in fp16 with transformers + PEFT (no Unsloth,
   which avoids the in-process state problem of D-034).
2. Convert the merged model to an f16 GGUF with llama.cpp's converter at a pinned commit, in
   its own virtual environment (the converter pins its own transformers version).
3. Quantize to Q4_K_M and Q8_0 with the prebuilt llama.cpp binary (sha256-checked).
4. Sanity check: serve the Q4_K_M file with ``llama-server`` on the CPU and answer dev
   examples, without and with the API's JSON-schema constraint, counting valid JSON,
   garbled names and exact matches.
5. Upload the GGUF files to the owner's private model repo.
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


def merge_adapter(adapter: ModelSpec, base: ModelSpec, out_dir: Path) -> Path:
    """Merge the adapter into the fp16 base and save it with the base model's tokenizer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        base.repo_id, revision=base.revision, dtype=torch.float16, device_map={"": 0}
    )
    model = PeftModel.from_pretrained(
        model, owner_repo(adapter.repo_id), revision=adapter.revision
    ).merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base.repo_id, revision=base.revision).save_pretrained(out_dir)
    del model
    torch.cuda.empty_cache()
    return out_dir


def fetch_binaries(cfg: LlamaCpp, work: Path) -> Path:
    """Download and check the prebuilt llama.cpp binaries; return the folder holding them."""
    archive = work / "llama-bin.tar.gz"
    urllib.request.urlretrieve(cfg.binary_url, archive)
    if sha256_of(archive) != cfg.binary_sha256:
        raise ChecksumError(f"{cfg.binary_url} does not match its pinned sha256")
    target = work / "llama-bin"
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    return find_binary(target, "llama-quantize").parent


def converter_python(cfg: LlamaCpp, work: Path) -> tuple[Path, Path]:
    """Check out llama.cpp at the pinned commit and build a venv for its converter."""
    src = work / "llama.cpp"
    src.mkdir(parents=True, exist_ok=True)
    _sh(["git", "-C", src, "init", "-q"])
    _sh(["git", "-C", src, "fetch", "-q", "--depth", "1", LLAMA_CPP_REPO, cfg.commit])
    _sh(["git", "-C", src, "checkout", "-q", "FETCH_HEAD"])
    venv = work / "convert-venv"
    _sh([sys.executable, "-m", "venv", venv])
    py = venv / "bin" / "python"
    reqs = src / "requirements" / "requirements-convert_hf_to_gguf.txt"
    _sh([py, "-m", "pip", "install", "-q", "-r", reqs])
    _sh([py, "-m", "pip", "install", "-q", src / "gguf-py"])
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
    cfg: Sanity,
    max_new_tokens: int,
    schemas: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[float]]:
    """Answer each prompt with llama-server (CPU, greedy), optionally constrained by a JSON
    schema per prompt (as the API does); return outputs and latencies."""
    env = {**os.environ, "LD_LIBRARY_PATH": str(bin_dir)}
    cmd = [str(bin_dir / "llama-server"), "-m", str(gguf), "-c", "2048"]
    cmd += ["-t", str(cfg.threads), "--host", "127.0.0.1", "--port", str(cfg.server_port)]
    server = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{cfg.server_port}"
    try:
        for _ in range(180):
            if server.poll() is not None:
                err = server.stderr.read().decode()[-2000:] if server.stderr else ""
                raise RuntimeError(f"llama-server exited: {err}")
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("llama-server did not become healthy in 3 minutes")
        outputs, latencies = [], []
        for i, prompt in enumerate(prompts):
            payload: dict[str, Any] = {
                "prompt": prompt,
                "n_predict": max_new_tokens,
                "temperature": 0.0,
                "cache_prompt": False,
            }
            if schemas is not None:
                payload["json_schema"] = schemas[i]
            t0 = time.perf_counter()
            reply = _post(f"{base}/completion", payload, timeout=300)
            latencies.append(time.perf_counter() - t0)
            outputs.append(str(reply.get("content", "")).strip())
        return outputs, latencies
    finally:
        server.terminate()
        server.wait(timeout=30)


def run(config_path: str | Path, smoke: bool, git_commit: str, out_dir: Path) -> dict[str, Any]:
    cfg = load_config(config_path, ReleaseConfig)
    ecfg = load_config(cfg.eval_config, EvalConfig)
    adapter, base = ecfg.models[cfg.adapter], ecfg.models["phi4mini_base"]
    if not adapter.adapter:
        raise ValueError(f"{cfg.adapter} is not an adapter in {cfg.eval_config}")
    quants = cfg.smoke.quantizations if smoke else cfg.quantizations
    work = cfg.work_dir
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    merged = merge_adapter(adapter, base, work / "merged")
    bin_dir = fetch_binaries(cfg.llama_cpp, work)
    py, convert = converter_python(cfg.llama_cpp, work)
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

    from transformers import AutoTokenizer

    tok: ChatTokenizer = AutoTokenizer.from_pretrained(base.repo_id, revision=base.revision)
    n = cfg.sanity.smoke_examples if smoke else cfg.sanity.examples
    dev = load_examples("dev", ecfg, Path("/kaggle/working/data"))[:n]
    prompts = [render_prompt(example_messages(ex), tok) for ex in dev]
    gguf = work / gguf_name("Q4_K_M")
    max_new = ecfg.generation.max_new_tokens
    outputs, latencies = sanity_check(bin_dir, gguf, prompts, cfg.sanity, max_new)
    schemas = [output_schema(ex.tools, cfg.sanity.max_calls) for ex in dev]
    c_outputs, c_latencies = sanity_check(bin_dir, gguf, prompts, cfg.sanity, max_new, schemas)
    repo = cfg.gguf_repo + (cfg.smoke.repo_suffix if smoke else "")
    repo_id = upload_model_files(
        files, repo, f"GGUF of {cfg.adapter}@{adapter.revision[:7]} (toolsense {git_commit[:7]})"
    )
    summary = {
        "smoke": smoke,
        "commit": git_commit,
        "adapter": cfg.adapter,
        "adapter_revision": adapter.revision,
        "files": {f.name: {"bytes": f.stat().st_size, "sha256": sha256_of(f)} for f in files},
        "hub_repo": repo_id,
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
    out_dir.mkdir(parents=True, exist_ok=True)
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
