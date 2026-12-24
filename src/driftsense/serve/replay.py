"""P8.3: live replay of real HDFS logs, online session building and live scoring.

1. `build_replay` picks every block whose FIRST line falls in the first N minutes of the
   test split and writes ALL their raw lines, in time order, to replay.log (plus the true
   labels, used only to show ground truth next to the live verdicts).
2. `SessionTracker` receives lines one at a time, groups them by block ID and scores a
   block whenever it has been quiet for `idle_s` seconds of LOG time.
   Why not "close the session after X quiet seconds"? Measured on the data: a block's
   lines can be hours apart (write now, delete later), so any fixed timeout cuts most
   sessions in half (300 s: 92% of train sessions). So verdicts are PROVISIONAL and are
   updated when more lines arrive; when the replay ends every block gets a FINAL verdict
   on all its lines - the same session the offline model sees.
3. `replay_events` drives the replay against the log clock (speed x real time) and
   yields events for the WebSocket: `session` (a verdict), `tick` (progress), `drift`
   (a drift-monitor check every `window` verdicts, v1.1, with what changed and how much it
   hurts, see explain.py), `done`.
4. Optionally (`drift=`), a simulated software update changes the log from part-way
   through, so the drift alarm can be seen live. Labels never change.

Build the replay file:
    uv run python -m driftsense.serve.replay --config configs/serve.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from driftsense.drift.monitor import LiveDriftMonitor
from driftsense.serve.explain import DriftExplainer
from driftsense.serve.service import HDFS_HEADER, DriftSenseService

BLOCK_ID = re.compile(r"blk_-?\d+")

# Simulated software updates for the live demo (v1.1). `reword`: three of the most common
# DataNode messages get new wording (about 30% of lines). `new_message`: a harmless new
# message is logged after "Receiving block" in about 20% of blocks.
DRIFTS = ("none", "reword", "new_message")
REWORDINGS = (
    ("Receiving block", "Getting block"),
    ("PacketResponder: Received block", "PacketResponder: Got block"),
    ("Deleting block", "Removing block"),
)
NEW_MESSAGE = "INFO dfs.DataBlockScanner: Checksum verified for {block}"


def simulate_update(raw: str, drift: str, rng: np.random.Generator) -> list[str]:
    """The line(s) a changed system would log instead of `raw`."""
    if drift == "reword":
        for old, new in REWORDINGS:
            raw = raw.replace(old, new)
        return [raw]
    if drift == "new_message" and "Receiving block" in raw and rng.random() < 0.2:
        header = HDFS_HEADER.match(raw)
        block = BLOCK_ID.search(raw)
        if header and block:
            stamp = raw[:13]
            return [raw, f"{stamp} {header['pid']} {NEW_MESSAGE.format(block=block.group())}"]
    return [raw]


def build_replay(cfg: dict) -> dict:
    sessions = pl.read_parquet(
        cfg["sessions"], columns=["block_id", "split", "label", "line_ids", "start"]
    ).filter(pl.col("split") == cfg["replay_split"])
    first = sessions["start"].min()
    chosen = sessions.filter(pl.col("start") < first + timedelta(minutes=cfg["replay_minutes"]))
    wanted = chosen["line_ids"].explode().unique().implode()
    lines = (
        pl.scan_parquet(Path(cfg["lines_dir"]) / "*.parquet")
        .filter(pl.col("line_id").is_in(wanted))
        .sort("timestamp", "line_id")
        .collect()
    )
    out = Path(cfg["bundle_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "replay.log").open("w", encoding="utf-8", newline="\n") as handle:
        for r in lines.iter_rows(named=True):
            handle.write(
                f"{r['timestamp']:%y%m%d %H%M%S} {r['pid']} {r['level']} "
                f"{r['component']}: {r['content']}\n"
            )
    labels = dict(zip(chosen["block_id"], chosen["label"].cast(int), strict=True))
    (out / "replay_labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return {
        "blocks": len(labels),
        "anomalies": int(sum(labels.values())),
        "lines": lines.height,
        "log_start": str(lines["timestamp"].min()),
        "log_end": str(lines["timestamp"].max()),
    }


@dataclass
class OpenSession:
    lines: list[str] = field(default_factory=list)
    last_seen: datetime | None = None
    dirty: bool = False  # has lines that are not scored yet
    verdict: dict | None = None


class SessionTracker:
    """Groups incoming lines by block ID and scores blocks that went quiet."""

    def __init__(self, service: DriftSenseService, labels: dict[str, int], idle_s: float = 60):
        self.service, self.labels, self.idle = service, labels, timedelta(seconds=idle_s)
        self.sessions: dict[str, OpenSession] = {}
        self.clock: datetime | None = None
        self.lines_seen = 0
        self.monitor = (
            LiveDriftMonitor(service.monitor, service.monitor_window)
            if service.monitor is not None
            else None
        )
        self.explainer = (
            DriftExplainer(service)
            if self.monitor is not None and service.fingerprinter is not None
            else None
        )
        self.drift_checks: list[dict] = []  # monitor results not yet sent as `drift` events
        self.drift_history: list[dict] = []  # every check, for the end-of-replay summary

    def feed(self, raw: str) -> None:
        header = HDFS_HEADER.match(raw)
        if header is None:
            return
        stamp = datetime.strptime(header["date"] + header["time"], "%y%m%d%H%M%S")
        self.clock = stamp if self.clock is None else max(self.clock, stamp)
        self.lines_seen += 1
        for block in dict.fromkeys(BLOCK_ID.findall(header["content"])):
            session = self.sessions.setdefault(block, OpenSession())
            session.lines.append(raw)
            session.last_seen, session.dirty = stamp, True

    def _score(self, block: str, final: bool) -> dict:
        session = self.sessions[block]
        result = self.service.score(session.lines, top_k=3)
        previous = session.verdict
        session.verdict, session.dirty = result, False
        if self.monitor is not None:
            ids = [line["template_id"] for line in result["lines"]]
            if self.explainer is not None:
                self.explainer.add(ids, result["gaps_s"], result["score"])
            check = self.monitor.add(
                result["n_lines"],
                result["n_new_templates"],
                self.service.session_vector(ids),
                result["score"],
            )
            if check is not None:
                if self.explainer is not None:
                    check |= self.explainer.report()
                check["log_time"] = f"{self.clock:%Y-%m-%d %H:%M:%S}" if self.clock else None
                self.drift_checks.append(check)
                self.drift_history.append(check)
        return {
            "type": "session",
            "block_id": block,
            "final": final,
            "n_lines": result["n_lines"],
            "score": round(result["score"], 4),
            "alert": result["alert"],
            "p_value": result["p_value"],
            "changed": previous is not None and previous["alert"] != result["alert"],
            "n_new_templates": result["n_new_templates"],
            "label": self.labels.get(block),
            "first_seen": session.lines[0][:13],
            "log_time": f"{session.last_seen:%Y-%m-%d %H:%M:%S}",
            "top_lines": [
                {k: line[k] for k in ("position", "text", "attention")}
                for line in result["top_lines"]
            ],
            # alerts carry every line so the dashboard can show the whole session
            "lines": [
                {k: line[k] for k in ("position", "text", "attention", "is_new_template")}
                for line in result["lines"]
            ]
            if result["alert"]
            else None,
        }

    def due(self) -> list[dict]:
        """Score every block with new lines that has been quiet for idle_s (log time)."""
        if self.clock is None:
            return []
        return [
            self._score(block, final=False)
            for block, s in list(self.sessions.items())
            if s.dirty and self.clock - s.last_seen >= self.idle
        ]

    def flush(self) -> list[dict]:
        """End of the log: a final verdict for every block on all its lines."""
        return [self._score(block, final=True) for block in self.sessions]

    def stats(self) -> dict:
        verdicts = [s.verdict for s in self.sessions.values() if s.verdict is not None]
        return {
            "type": "tick",
            "log_time": f"{self.clock:%Y-%m-%d %H:%M:%S}" if self.clock else None,
            "lines": self.lines_seen,
            "blocks": len(self.sessions),
            "scored": len(verdicts),
            "alerts": sum(v["alert"] for v in verdicts),
        }


def summarize(final_events: list[dict], provisional_events: list[dict]) -> dict:
    labelled = [e for e in final_events if e["label"] is not None]
    tp = sum(e["alert"] and e["label"] == 1 for e in labelled)
    fp = sum(e["alert"] and e["label"] == 0 for e in labelled)
    fn = sum(not e["alert"] and e["label"] == 1 for e in labelled)
    false_provisional = {
        e["block_id"] for e in provisional_events if e["alert"] and e["label"] == 0
    }
    return {
        "type": "done",
        "blocks": len(final_events),
        "anomalies": sum(e["label"] == 1 for e in labelled),
        "alerts": tp + fp,
        "true_alerts": tp,
        "false_alerts": fp,
        "missed": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "provisional_verdicts": len(provisional_events),
        "normal_blocks_with_a_provisional_alert": len(false_provisional),
    }


def drift_summary(checks: list[dict]) -> dict:
    first = next((c for c in checks if c["alarm"]), None)
    return {
        "drift_checks": len(checks),
        "drift_alarms": sum(c["alarm"] for c in checks),
        "first_drift_alarm": first["check"] if first else None,
    }


async def replay_events(
    service: DriftSenseService,
    log_path: Path,
    labels: dict[str, int],
    speed: float = 100.0,
    idle_s: float = 60.0,
    max_wait_s: float = 2.0,
    tick_every_s: float = 0.5,
    drift: str = "none",
    drift_after: float = 0.5,
):
    """Yield live events. speed = log seconds per wall second (0 = as fast as possible);
    a quiet stretch in the log never makes the stream wait more than max_wait_s.
    drift = a simulated software update (see DRIFTS) from `drift_after` of the lines on."""
    if drift not in DRIFTS:
        raise ValueError(f"drift must be one of {DRIFTS}")
    tracker = SessionTracker(service, labels, idle_s)
    rng = np.random.default_rng(0)
    with log_path.open(encoding="utf-8") as handle:
        total = sum(1 for _ in handle)
    change_at = int(total * drift_after) if drift != "none" else total + 1
    if drift != "none":
        yield {"type": "update", "drift": drift, "from_line": change_at, "of_lines": total}
    provisional: list[dict] = []
    log_start = wall_start = None
    last_tick = time.perf_counter()
    with log_path.open(encoding="utf-8") as handle:
        for number, raw in enumerate(handle):
            raw = raw.rstrip("\n")
            header = HDFS_HEADER.match(raw)
            if header is None:
                continue
            changed = simulate_update(raw, drift, rng) if number >= change_at else [raw]
            if speed > 0:
                stamp = datetime.strptime(header["date"] + header["time"], "%y%m%d%H%M%S")
                if log_start is None:
                    log_start, wall_start = stamp, time.perf_counter()
                due_at = wall_start + (stamp - log_start).total_seconds() / speed
                wait = due_at - time.perf_counter()
                if wait > max_wait_s:  # skip long quiet stretches of the log
                    wall_start -= wait - max_wait_s
                    wait = max_wait_s
                if wait > 0:
                    await asyncio.sleep(wait)
            for line in changed:
                tracker.feed(line)
            for event in tracker.due():
                provisional.append(event)
                yield event
            while tracker.drift_checks:
                yield tracker.drift_checks.pop(0)
            if time.perf_counter() - last_tick >= tick_every_s:
                last_tick = time.perf_counter()
                yield tracker.stats()
                await asyncio.sleep(0)  # let the server send messages
    final = tracker.flush()
    for event in final:
        yield event
    while tracker.drift_checks:  # checks that the final verdicts completed
        yield tracker.drift_checks.pop(0)
    yield tracker.stats()
    yield summarize(final, provisional) | {"drift": drift} | drift_summary(tracker.drift_history)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the live-replay log.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg.setdefault("lines_dir", "data/interim/hdfs_lines")
    print(json.dumps(build_replay(cfg), indent=2))


if __name__ == "__main__":
    main()
