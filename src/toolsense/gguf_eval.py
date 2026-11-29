"""Evaluate GGUF files through llama.cpp's server, with and without schema constraints (M8).

The same prompt as every other evaluation (rendered with the base model's chat template),
greedy decoding and the same token limit. "Constrained" passes the JSON schema built from
each example's own tools (``toolsense.serve.output_schema``), exactly as the API does.
Predictions are written as run folders that ``toolsense.evaluate`` scores on the Mac.
"""

import json
import logging
import os
import subprocess
import time
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from toolsense.evaluate import Prediction
from toolsense.schema import Example
from toolsense.serve import output_schema

logger = logging.getLogger(__name__)


def _post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        result: dict[str, Any] = json.load(r)
        return result


def peak_rss_mb(pid: int) -> float | None:
    """Peak resident memory of a process on Linux (VmHWM), in MB; None elsewhere."""
    status = Path(f"/proc/{pid}/status")
    if not status.is_file():
        return None
    for line in status.read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return None


class LlamaServer:
    """A running ``llama-server``; use :func:`llama_server` to start one."""

    def __init__(self, base_url: str, process: subprocess.Popen[bytes]) -> None:
        self.base_url = base_url
        self.process = process

    def complete(
        self, prompt: str, max_new_tokens: int, schema: dict[str, Any] | None = None
    ) -> tuple[str, float]:
        """Greedy completion of a raw prompt; return the text and the latency in seconds."""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_new_tokens,
            "temperature": 0.0,
            "cache_prompt": False,
        }
        if schema is not None:
            payload["json_schema"] = schema
        t0 = time.perf_counter()
        reply = _post(f"{self.base_url}/completion", payload, timeout=600)
        return str(reply.get("content", "")).strip(), time.perf_counter() - t0

    def peak_memory_mb(self) -> float | None:
        return peak_rss_mb(self.process.pid)


@contextmanager
def llama_server(
    bin_dir: Path,
    gguf: Path,
    log: Path,
    port: int,
    threads: int,
    gpu_layers: int = 0,
    parallel: int = 1,
    n_ctx: int = 4096,
) -> Iterator[LlamaServer]:
    """Start llama-server, wait until it is healthy, and stop it afterwards.

    ``n_ctx`` is the total context, shared by the ``parallel`` slots. The log goes to a file
    (an unread pipe can fill up and hang the server).
    """
    env = {**os.environ, "LD_LIBRARY_PATH": str(bin_dir)}
    cmd = [str(bin_dir / "llama-server"), "-m", str(gguf), "-c", str(n_ctx * parallel)]
    cmd += ["-np", str(parallel), "-t", str(threads), "-ngl", str(gpu_layers)]
    cmd += ["--host", "127.0.0.1", "--port", str(port)]
    base = f"http://127.0.0.1:{port}"
    with log.open("w") as log_file:
        process = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited: {log.read_text()[-2000:]}")
                try:
                    with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("llama-server did not become healthy in 5 minutes")
            yield LlamaServer(base, process)
        except Exception:
            logger.error("llama-server log tail:\n%s", log.read_text()[-3000:])
            raise
        finally:
            process.terminate()
            process.wait(timeout=60)


def generate_gguf(
    server: LlamaServer,
    examples: Sequence[Example],
    render: Callable[[Example], str],
    max_new_tokens: int,
    constrained: bool,
    max_calls: int,
    workers: int = 1,
) -> list[Prediction]:
    """Answer every example; a failed request is recorded as an error (it counts as wrong)."""

    def one(ex: Example) -> Prediction:
        schema = output_schema(ex.tools, max_calls) if constrained else None
        try:
            text, latency = server.complete(render(ex), max_new_tokens, schema)
            return Prediction(id=ex.id, output=text, latency_s=latency)
        except Exception as e:
            return Prediction(id=ex.id, error=f"{type(e).__name__}: {e}"[:300])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, examples))
