# ToolSense API (M7.5): the FastAPI service with llama-cpp-python on the CPU.
#
#   docker build -f app/Dockerfile -t toolsense-api .
#   docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" \
#     -e TOOLSENSE_GGUF=/models/toolsense-phi4mini-Q4_K_M.gguf toolsense-api
#   curl localhost:8000/health
#
# Without TOOLSENSE_GGUF (or TOOLSENSE_GGUF_REPO) the API runs the deterministic fake model.
# The model file is mounted at run time, never baked into the image.

# --- build llama-cpp-python once (it compiles llama.cpp; a few minutes) ---
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
# GGML_NATIVE=OFF: portable CPU code, so the image runs on machines other than the build host.
RUN CMAKE_ARGS="-DGGML_NATIVE=OFF" \
    pip wheel --no-cache-dir --no-deps --wheel-dir /wheels llama-cpp-python==0.3.38

# --- runtime ---
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /srv
ENV UV_PROJECT_ENVIRONMENT=/srv/.venv UV_COMPILE_BYTECODE=1 PATH="/srv/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra serve
COPY --from=build /wheels /wheels
RUN uv pip install --no-cache /wheels/*.whl && rm -rf /wheels
COPY app/__init__.py app/api.py ./app/
COPY configs/serve.yaml configs/monitor.yaml configs/drift_reference.json ./configs/
RUN useradd --create-home toolsense
USER toolsense
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
