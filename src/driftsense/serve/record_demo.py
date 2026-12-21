"""P10.2: record the real model for the static online demo (free static hosting has no
Python server). Runs the live replay at full speed and saves every event, plus the
/health, /replay and /score answers the dashboard needs, into frontend/public/demo/.

Every number in the static demo therefore comes from the real model; the dashboard
labels it as a recording.

    uv run python -m driftsense.serve.record_demo
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from driftsense.serve.app import VERSION, default_embedder
from driftsense.serve.replay import DRIFTS, replay_events
from driftsense.serve.service import DriftSenseService

EXAMPLES = Path(__file__).parent / "example_session.json"
TICK_LINES = 250
WRITE_ERROR = (
    "081111 075650 23918 WARN dfs.DataNode$DataXceiver: writeBlock blk_2197164391985101107 "
    "received exception java.io.IOException: Could not read from stream"
)


def compact(event: dict) -> dict:
    """Keep what the dashboard draws; verdicts that are not alerts drop their line text."""
    if event["type"] == "session" and not event["alert"]:
        event = {k: v for k, v in event.items() if k not in ("top_lines", "lines")}
        event["top_lines"], event["lines"] = [], None
    return event


async def record(service: DriftSenseService, bundle: Path, drift: str = "none") -> list[dict]:
    labels = json.loads((bundle / "replay_labels.json").read_text(encoding="utf-8"))
    events, last_tick_lines = [], -TICK_LINES
    async for event in replay_events(
        service, bundle / "replay.log", labels, speed=0, idle_s=60, tick_every_s=0, drift=drift
    ):
        if event["type"] == "tick":  # one progress tick per TICK_LINES lines is plenty
            if event["lines"] - last_tick_lines < TICK_LINES:
                continue
            last_tick_lines = event["lines"]
        events.append(compact(event))
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the static demo.")
    parser.add_argument("--bundle", type=Path, default=Path("models/serving"))
    parser.add_argument("--out", type=Path, default=Path("frontend/public/demo"))
    args = parser.parse_args()
    service = DriftSenseService(args.bundle, embedder=default_embedder(args.bundle))
    args.out.mkdir(parents=True, exist_ok=True)

    normal = json.loads(EXAMPLES.read_text(encoding="utf-8"))["lines"]
    with_error = normal[:5] + [WRITE_ERROR] + normal[5:]
    scores = {"normal": service.score(normal), "withError": service.score(with_error)}

    with (args.bundle / "replay.log").open(encoding="utf-8") as handle:
        n_lines = sum(1 for _ in handle)
    labels = json.loads((args.bundle / "replay_labels.json").read_text(encoding="utf-8"))
    snapshot = {
        "health": {"status": "ok", "version": VERSION, "model": service.info()},
        "replay": {"blocks": len(labels), "anomalies": sum(labels.values()), "lines": n_lines},
        "scores": scores,
    }
    (args.out / "snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    # one recording per simulated software update (v1.1), each with a fresh service so
    # message types learned online in one run do not leak into the next
    for drift in DRIFTS:
        fresh = DriftSenseService(args.bundle, embedder=default_embedder(args.bundle))
        events = asyncio.run(record(fresh, args.bundle, drift))
        name = "replay_events.json" if drift == "none" else f"replay_events_{drift}.json"
        (args.out / name).write_text(json.dumps(events, separators=(",", ":")), encoding="utf-8")
        done = events[-1]
        print(
            f"{drift}: {len(events)} events, {(args.out / name).stat().st_size / 1e6:.1f} MB;"
            f" {done['true_alerts']}/{done['anomalies']} caught, {done['false_alerts']} false;"
            f" drift alarms {done.get('drift_alarms')}/{done.get('drift_checks')}"
        )
    print(f"example scores {scores['normal']['score']:.2f} / {scores['withError']['score']:.2f}")


if __name__ == "__main__":
    main()
