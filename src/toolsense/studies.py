"""Constrained-decoding and quantization study (M8, on Kaggle)::

    !python -m toolsense.studies --config configs/studies.yaml --commit $COMMIT [--smoke]

For each GGUF file (F16, Q8_0, Q4_K_M of the shipped adapter), answer dev and the BFCL dev
subset on the T4 through llama.cpp's CUDA build, once unconstrained and once constrained by
each example's JSON schema. Each run becomes a folder that ``toolsense.evaluate`` scores on
the Mac. Then measure what a laptop would see: latency and peak memory on the CPU build.
"""

import argparse
import datetime as dt
import json
import logging
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from toolsense.config import StrictModel, load_config
from toolsense.eval_config import EvalConfig
from toolsense.evaluate import RunInfo, SplitName
from toolsense.export import (
    ReleaseConfig,
    checkout_llama_cpp,
    converter_python,
    fetch_archive,
    fetch_binaries,
    find_binary,
    gguf_name,
    merge_adapter,
)
from toolsense.generate import data_fingerprint, load_examples, write_run
from toolsense.gguf_eval import generate_gguf, gpu_memory_mb, has_cuda_device, llama_server
from toolsense.hub import owner_repo
from toolsense.prompting import PROMPT_VERSION, ChatTokenizer, example_messages, render_prompt
from toolsense.schema import Example

logger = logging.getLogger(__name__)


class Archive(StrictModel):
    url: str
    sha256: str = Field(min_length=64, max_length=64)


class CpuLatency(StrictModel):
    examples: int = Field(gt=0)
    threads: int = Field(gt=0)
    quantizations: list[str]


class StudiesSmoke(StrictModel):
    examples: int = Field(gt=0)
    quantizations: list[str]


class StudiesConfig(StrictModel):
    release_config: Path
    gguf_revision: str = Field(min_length=40, max_length=40)
    quantizations: list[str]
    splits: list[SplitName]
    gpu_binary: Archive  # llama.cpp CUDA 12.8 build (runs on Kaggle's newer CUDA driver)
    gpu_runtime: Archive  # the matching CUDA runtime libraries
    parallel: int = Field(gt=0)
    port: int = Field(gt=1024)
    max_calls: int = Field(gt=0)
    work_dir: Path
    cpu_latency: CpuLatency
    smoke: StudiesSmoke


def run_name(quant: str, constrained: bool) -> str:
    return f"gguf_{quant.lower()}_{'constrained' if constrained else 'free'}"


def latency_stats(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean_s": round(statistics.fmean(ordered), 2),
        "p50_s": round(ordered[len(ordered) // 2], 2),
        "p90_s": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))], 2),
    }


def gpu_binaries(cfg: StudiesConfig, rcfg: ReleaseConfig, work: Path) -> Path:
    """A llama-server that sees the GPU: the prebuilt CUDA build if this system can run it
    (it needs a recent glibc), otherwise llama.cpp compiled here for the T4 (sm_75)."""
    gpu_root = fetch_archive(cfg.gpu_binary.url, cfg.gpu_binary.sha256, work / "llama-gpu")
    fetch_archive(cfg.gpu_runtime.url, cfg.gpu_runtime.sha256, gpu_root)
    gpu_bin = find_binary(gpu_root, "llama-server").parent
    for lib in gpu_root.rglob("libcu*.so*"):  # the runtime libraries next to the server
        if lib.parent != gpu_bin and not (gpu_bin / lib.name).exists():
            shutil.copy(lib, gpu_bin / lib.name, follow_symlinks=True)
    ok, detail = has_cuda_device(gpu_bin)
    if ok:
        logger.info("using the prebuilt CUDA llama-server")
        (work / "gpu_build.txt").write_text("prebuilt")
        return gpu_bin
    logger.warning("prebuilt CUDA llama-server can't run here (%s); compiling for the T4", detail)
    src = checkout_llama_cpp(rcfg.llama_cpp, work)
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).is_file():
        raise RuntimeError(f"no usable CUDA llama-server and no nvcc to build one: {detail}")
    if shutil.which("cmake") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cmake"], check=True)
    build = src / "build-cuda"
    configure = ["cmake", "-S", str(src), "-B", str(build), "-DGGML_CUDA=ON"]
    configure += ["-DCMAKE_CUDA_ARCHITECTURES=75", f"-DCMAKE_CUDA_COMPILER={nvcc}"]
    configure += ["-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"]
    subprocess.run(configure, check=True)
    subprocess.run(
        ["cmake", "--build", str(build), "--target", "llama-server", "-j", "4"], check=True
    )
    gpu_bin = find_binary(build, "llama-server").parent
    ok, detail = has_cuda_device(gpu_bin)
    if not ok:
        raise RuntimeError(f"the compiled llama-server doesn't see the GPU: {detail}")
    (work / "gpu_build.txt").write_text("compiled for sm_75")
    return gpu_bin


def prepare_files(
    cfg: StudiesConfig, rcfg: ReleaseConfig, ecfg: EvalConfig, quants: list[str], work: Path
) -> tuple[dict[str, Path], Path, Path]:
    """The GGUF files (downloaded, or rebuilt for F16), and the CPU and GPU binary folders."""
    from huggingface_hub import hf_hub_download

    cpu_bin = fetch_binaries(rcfg.llama_cpp, work)
    gpu_bin = gpu_binaries(cfg, rcfg, work)  # checked first, before the large downloads
    files: dict[str, Path] = {}
    repo = owner_repo(rcfg.gguf_repo)
    for quant in quants:
        if quant == "F16":  # not stored on the Hub (7.7 GB); rebuilt from the adapter
            py, convert = converter_python(rcfg.llama_cpp, work)
            adapter, base = ecfg.models[rcfg.adapter], ecfg.models["phi4mini_base"]
            merged = merge_adapter(adapter, base, work / "merged")
            files[quant] = work / gguf_name("F16")
            subprocess.run(
                [
                    str(py),
                    str(convert),
                    str(merged),
                    "--outfile",
                    str(files[quant]),
                    "--outtype",
                    "f16",
                ],
                check=True,
            )
            shutil.rmtree(merged)
        else:
            files[quant] = Path(
                hf_hub_download(repo, gguf_name(quant), revision=cfg.gguf_revision, local_dir=work)
            )
    return files, cpu_bin, gpu_bin


def run(
    config_path: str | Path,
    smoke: bool,
    git_commit: str,
    out_root: Path,
    quantizations: list[str] | None = None,
    gguf_revision: str | None = None,
    cpu: bool = True,
) -> dict[str, Any]:
    """``quantizations``, ``gguf_revision`` and ``cpu`` override the config (the export
    notebook re-checks only its fresh Q4_K_M file, without the CPU timing)."""
    cfg = load_config(config_path, StudiesConfig)
    if quantizations is not None or gguf_revision is not None:
        cfg = cfg.model_copy(
            update={
                "quantizations": quantizations or cfg.quantizations,
                "gguf_revision": gguf_revision or cfg.gguf_revision,
                "smoke": cfg.smoke.model_copy(
                    update={"quantizations": quantizations or cfg.smoke.quantizations}
                ),
            }
        )
    rcfg = load_config(cfg.release_config, ReleaseConfig)
    ecfg = load_config(rcfg.eval_config, EvalConfig)
    base = ecfg.models["phi4mini_base"]
    quants = cfg.smoke.quantizations if smoke else cfg.quantizations
    work = cfg.work_dir
    work.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files, cpu_bin, gpu_bin = prepare_files(cfg, rcfg, ecfg, quants, work)

    from transformers import AutoTokenizer

    tok: ChatTokenizer = AutoTokenizer.from_pretrained(base.repo_id, revision=base.revision)
    cache = Path("/kaggle/working/data")  # outside the uploaded outputs
    data: dict[SplitName, list[Example]] = {}
    for split in cfg.splits:
        examples = load_examples(split, ecfg, cache)
        data[split] = examples[: cfg.smoke.examples] if smoke else examples
    prompts = {
        ex.id: render_prompt(example_messages(ex), tok) for exs in data.values() for ex in exs
    }

    def render(ex: Example) -> str:
        return prompts[ex.id]

    adapter_rev = ecfg.models[rcfg.adapter].revision
    summary_file = out_root / "studies_summary.json"

    def save() -> None:  # after every step, so a late failure keeps what finished
        summary["minutes_total"] = round((time.time() - t0) / 60, 1)
        summary_file.write_text(json.dumps(summary, indent=2) + "\n")

    summary: dict[str, Any] = {
        "smoke": smoke,
        "commit": git_commit,
        "gpu_build": (work / "gpu_build.txt").read_text(),
        "files": {},
        "gpu": {},
        "cpu": {},
    }
    max_new = ecfg.generation.max_new_tokens
    for quant in quants:
        summary["files"][quant] = {"bytes": files[quant].stat().st_size}
        log = out_root / f"llama-server-gpu-{quant}.log"
        with llama_server(
            gpu_bin, files[quant], log, cfg.port, threads=4, gpu_layers=999, parallel=cfg.parallel
        ) as server:
            summary["gpu"][quant] = {"vram_mb": gpu_memory_mb()}
            for split, examples in data.items():
                for constrained in (False, True):
                    name = run_name(quant, constrained)
                    t1 = time.time()
                    preds = generate_gguf(
                        server,
                        examples,
                        render,
                        max_new,
                        constrained,
                        cfg.max_calls,
                        workers=cfg.parallel,
                    )
                    info = RunInfo.model_validate(
                        {
                            "model": name,
                            # F16 is rebuilt from the adapter; the others are the GGUF repo's.
                            "model_revision": adapter_rev if quant == "F16" else cfg.gguf_revision,
                            "split": split,
                            "git_commit": git_commit,
                            "date": dt.date.today().isoformat(),
                            "smoke": smoke,
                            "hardware": f"Kaggle T4, llama.cpp CUDA, {cfg.parallel} slots",
                            "model_repo": rcfg.gguf_repo,
                            "gguf_file": gguf_name(quant),
                            "quantization": quant,
                            "constrained": constrained,
                            "prompt_version": PROMPT_VERSION,
                            "do_sample": False,
                            "max_new_tokens": max_new,
                            "adapter": rcfg.adapter,
                            **data_fingerprint(split, ecfg, cache),
                        }
                    )
                    folder = out_root / f"{name}-{split}{'-smoke' if smoke else ''}"
                    write_run(folder, info, preds)
                    summary["gpu"][quant][f"{split}_{'constrained' if constrained else 'free'}"] = {
                        "errors": sum(p.error is not None for p in preds),
                        "minutes": round((time.time() - t1) / 60, 1),
                    }
                    logger.info("%s on %s done", name, split)
                    save()
                    if server.process.poll() is not None:
                        raise RuntimeError(f"llama-server stopped during {name} on {split}")
    # What a laptop would see: one request at a time on the CPU build.
    sample = data["dev"][: cfg.cpu_latency.examples]
    for quant in [q for q in cfg.cpu_latency.quantizations if q in files and cpu]:
        log = out_root / f"llama-server-cpu-{quant}.log"
        with llama_server(
            cpu_bin, files[quant], log, cfg.port, threads=cfg.cpu_latency.threads
        ) as server:
            entry: dict[str, Any] = {}
            for constrained in (False, True):
                preds = generate_gguf(server, sample, render, max_new, constrained, cfg.max_calls)
                lat = [p.latency_s for p in preds if p.latency_s is not None]
                entry["constrained" if constrained else "free"] = latency_stats(lat) if lat else {}
            entry["peak_rss_mb"] = server.peak_memory_mb()
            summary["cpu"][quant] = entry
            save()
    summary["cpu_hardware"] = (
        f"Kaggle CPU, {cfg.cpu_latency.threads} threads, one request at a time"
    )
    save()
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/studies.yaml")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-root", type=Path, default=Path("/kaggle/working/outputs"))
    parser.add_argument("--quantizations", nargs="+", help="override the config's files")
    parser.add_argument("--gguf-revision", help="override the config's GGUF repo revision")
    parser.add_argument("--no-cpu", action="store_true", help="skip the CPU latency step")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    summary = run(
        args.config,
        args.smoke,
        args.commit,
        args.out_root,
        args.quantizations,
        args.gguf_revision,
        cpu=not args.no_cpu,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
