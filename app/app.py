"""ToolSense demo (Gradio, M7.4): pick a tool set, type a request, see the tool call.

Run locally (the fake model unless a GGUF is configured, see ``toolsense.serve.load_engine``)::

    uv run --extra demo python app/app.py
    TOOLSENSE_GGUF=models/toolsense-phi4mini-Q4_K_M.gguf \\
        uv run --extra demo --extra serve python app/app.py

The model's calls are only shown, never executed.
"""

import os
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # so the Space can import the package from the repo

from toolsense.config import load_config  # noqa: E402
from toolsense.demo import EXAMPLES, TOOL_SETS, answer, tools_text  # noqa: E402
from toolsense.monitor import DriftMonitor, MonitorConfig, Observer  # noqa: E402
from toolsense.serve import ServeConfig, ToolCaller, load_engine  # noqa: E402
from toolsense.tracing import tracer_from_env  # noqa: E402

CFG = load_config(
    Path(os.environ.get("TOOLSENSE_CONFIG", ROOT / "configs/serve.yaml")), ServeConfig
)
MONITOR = DriftMonitor.from_config(load_config(ROOT / "configs/monitor.yaml", MonitorConfig), ROOT)
ENGINE = load_engine(CFG)
TRACER = tracer_from_env(ENGINE.name)
TRACING: list[Observer] = [TRACER] if TRACER else []
CONSTRAINED = ToolCaller(
    ENGINE, CFG.model_copy(update={"constrained": True}), [MONITOR.add, *TRACING]
)
# Free decoding is the demo's comparison mode; drift is measured on what the API serves.
FREE = ToolCaller(ENGINE, CFG.model_copy(update={"constrained": False}), TRACING)

INTRO = """
# ToolSense: reliable tool calls from a small open model

Pick a tool set, type a request, and see which tool call **Phi-4-mini fine-tuned with QLoRA**
would make, or `[]` when no tool fits or details are missing. Every answer is checked: valid
JSON, a tool from the list, and arguments that match its schema. **Calls are only shown,
never executed.**
"""

CREDITS = """
**Demo model, not for production use.** It runs a 4-bit GGUF on a CPU, so an answer takes a
few seconds. The tool sets are invented examples.

Base model: [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct)
(Microsoft, MIT). Training data: Glaive function-calling v2 (Apache 2.0). Benchmark: the
Berkeley Function Calling Leaderboard (Apache 2.0). Built with Unsloth, TRL, PEFT, llama.cpp
and Gradio.

**Anonymous technical metrics are recorded** (input length, tool count, latency and whether
the answer was a refusal, invalid or a made-up tool name), never the text you type.
"""

MONITORING = """
### Drift monitor
Recent requests (in memory, last {window}) compared with the training data using the
Population Stability Index: under {moderate} is stable, {moderate} to {drift} is moderate,
{drift} or more is drift. PSI needs at least {min_samples} requests.
"""


def run(tools_json: str, message: str, constrained: bool) -> tuple[str, str, str]:
    result = answer(CONSTRAINED if constrained else FREE, tools_json, message)
    return result.calls_json, result.verdict, result.details


def drift_rows() -> list[list[object]]:
    return [
        [r["feature"], "-" if r["psi"] is None else r["psi"], r["status"], r["recent"], r["n"]]
        for r in MONITOR.report()
    ]


def pick_set(name: str) -> tuple[str, dict[str, object]]:
    return tools_text(name), gr.update(choices=EXAMPLES[name], value=EXAMPLES[name][0])


with gr.Blocks(title="ToolSense") as demo, gr.Tabs():
    with gr.Tab("Demo"):
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column():
                tool_set = gr.Radio(list(TOOL_SETS), value="Orders", label="Tool set")
                tools = gr.Code(
                    tools_text("Orders"), language="json", label="Tools (editable JSON)"
                )
            with gr.Column():
                example = gr.Dropdown(
                    EXAMPLES["Orders"], value=EXAMPLES["Orders"][0], label="Example requests"
                )
                message = gr.Textbox(EXAMPLES["Orders"][0], label="Request", lines=2)
                constrained = gr.Checkbox(True, label="Constrained decoding (JSON schema)")
                button = gr.Button("Get tool call", variant="primary")
                calls = gr.Code(language="json", label="Tool calls")
                verdict = gr.Textbox(label="Check")
                details = gr.Textbox(label="Details")
        gr.Markdown(CREDITS)
        tool_set.change(pick_set, tool_set, [tools, example])
        example.change(lambda text: text, example, message)
        button.click(run, [tools, message, constrained], [calls, verdict, details])
        message.submit(run, [tools, message, constrained], [calls, verdict, details])
    with gr.Tab("Monitoring"):
        gr.Markdown(
            MONITORING.format(
                window=MONITOR.cfg.window,
                moderate=MONITOR.cfg.psi_moderate,
                drift=MONITOR.cfg.psi_drift,
                min_samples=MONITOR.cfg.min_samples,
            )
        )
        table = gr.Dataframe(
            drift_rows(), headers=["Feature", "PSI", "Status", "Recent", "Requests"]
        )
        gr.Button("Refresh").click(drift_rows, None, table)

if __name__ == "__main__":
    demo.launch()
