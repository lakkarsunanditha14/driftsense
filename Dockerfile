# DriftSense: the scoring API and the dashboard in one container (port 7860, as Hugging
# Face Spaces expects). Build from the project root:
#     docker build -t driftsense .
# CI builds only the `app` stage (no trained model needed); the final stage adds the
# model bundle from models/serving (make it with: uv run python -m driftsense.serve.bundle
# --config configs/serve.yaml, then the replay step).

# ---- 1. build the dashboard -------------------------------------------------------
FROM node:26-slim AS dashboard
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- 2. the Python app, without a model -------------------------------------------
FROM python:3.11-slim AS app
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"
RUN useradd --create-home --uid 1000 user
WORKDIR /app

# dependencies first (cached between builds): main + the `serve` group only
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-default-groups --group serve --no-install-project
COPY src/ src/
RUN uv sync --frozen --no-default-groups --group serve

# MiniLM, used to read log messages first seen while serving (downloaded once, here)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"
COPY --from=dashboard /frontend/dist frontend/dist

# ---- 3. add the trained model ---------------------------------------------------------
FROM app AS final
COPY models/serving/ models/serving/
RUN chown -R user /app
USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health')"
CMD ["uvicorn", "driftsense.serve.app:app", "--host", "0.0.0.0", "--port", "7860"]
