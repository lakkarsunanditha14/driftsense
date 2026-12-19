"""P8.2: the DriftSense REST API.

Run locally:
    uv run uvicorn driftsense.serve.app:app --port 8000
then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from driftsense.serve.schemas import (
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
    TemplateItem,
)
from driftsense.serve.service import NEW_ID_START, DriftSenseService

VERSION = "0.1.0"


def default_embedder(bundle_dir: Path):
    """MiniLM for templates first seen while serving; None if it cannot be loaded."""
    try:
        from driftsense.features.embeddings import TemplateEmbedder

        cache = bundle_dir / "minilm_cache.npz"
        return TemplateEmbedder(cache if cache.exists() else None)
    except ImportError:
        return None


def create_app(bundle_dir: Path | None = None, embedder="default") -> FastAPI:
    bundle_dir = Path(bundle_dir or os.environ.get("DRIFTSENSE_BUNDLE", "models/serving"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        emb = default_embedder(bundle_dir) if embedder == "default" else embedder
        app.state.service = DriftSenseService(bundle_dir, embedder=emb)
        yield

    app = FastAPI(
        title="DriftSense API",
        version=VERSION,
        description="Drift-robust, calibrated log anomaly detection: send the log lines of "
        "one session, get an anomaly score, an alert, a conformal p-value and the lines "
        "that drove the decision.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=VERSION, model=app.state.service.info())

    @app.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest) -> ScoreResponse:
        try:
            result = app.state.service.score(request.lines, request.gaps_s, request.top_k)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return ScoreResponse(**result)

    @app.get("/templates", response_model=list[TemplateItem])
    def templates() -> list[TemplateItem]:
        return [
            TemplateItem(template_id=k, template=v, learned_online=k >= NEW_ID_START)
            for k, v in sorted(app.state.service.templates.items())
        ]

    return app


app = create_app()
