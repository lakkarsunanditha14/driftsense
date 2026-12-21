"""P8.2: the DriftSense REST API.

Run locally:
    uv run uvicorn driftsense.serve.app:app --port 8000
then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from driftsense.serve.replay import replay_events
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


def create_app(
    bundle_dir: Path | None = None, embedder="default", static_dir: Path | None = None
) -> FastAPI:
    bundle_dir = Path(bundle_dir or os.environ.get("DRIFTSENSE_BUNDLE", "models/serving"))
    static_dir = Path(static_dir or os.environ.get("DRIFTSENSE_STATIC", "frontend/dist"))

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

    def replay_files() -> tuple:
        log, labels = bundle_dir / "replay.log", bundle_dir / "replay_labels.json"
        if not log.exists() or not labels.exists():
            return None, None
        return log, json.loads(labels.read_text(encoding="utf-8"))

    @app.get("/replay")
    def replay_info() -> dict:
        """What the live stream will replay (real HDFS test-period logs)."""
        log, labels = replay_files()
        if log is None:
            raise HTTPException(status_code=404, detail="no replay log in the bundle")
        with log.open(encoding="utf-8") as handle:
            lines = sum(1 for _ in handle)
        return {"blocks": len(labels), "anomalies": sum(labels.values()), "lines": lines}

    @app.websocket("/ws/stream")
    async def stream(
        websocket: WebSocket,
        speed: float = Query(60.0, ge=0, le=100_000, description="log seconds per second"),
        idle_s: float = Query(60.0, gt=0, le=3600, description="quiet time before scoring"),
        drift: str = Query(
            "none",
            pattern="^(none|reword|new_message)$",
            description="simulate a software update half-way through the replay",
        ),
    ):
        """Replay real logs line by line and push live verdicts.

        Messages (JSON): `session` = a verdict for one block (provisional or final),
        `tick` = progress, `drift` = a drift-monitor check, `update` = the simulated
        software update starts, `done` = summary against the true labels, `error`.
        """
        await websocket.accept()
        log, labels = replay_files()
        if log is None:
            await websocket.send_json({"type": "error", "detail": "no replay log in the bundle"})
            await websocket.close()
            return
        try:
            async for event in replay_events(
                app.state.service, log, labels, speed=speed, idle_s=idle_s, drift=drift
            ):
                await websocket.send_json(event)
            await websocket.close()
        except WebSocketDisconnect:
            return  # the browser went away: stop replaying

    # The built dashboard (npm run build), served at / so the API and the dashboard share
    # one address. Mounted last: every API route above wins over a file of the same name.
    if (static_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="dashboard")

    return app


app = create_app()
