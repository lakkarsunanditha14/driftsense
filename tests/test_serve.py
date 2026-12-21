"""Integration tests for the API, on a tiny model bundle (no project data needed)."""

import json

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from driftsense.export.onnx_model import export_onnx
from driftsense.models.driftsense import DriftSense
from driftsense.serve.app import create_app
from driftsense.serve.service import NEW_ID_START, mask

TEMPLATES = {
    1: "Receiving block <BLK> src: /<IP> dest: /<IP>",
    2: "PacketResponder <NUM> for block <BLK> terminating",
    3: "Received block <BLK> of size <NUM> from /<IP>",
    4: "Unexpected error trying to delete block <BLK>",
}
NORMAL = [
    "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_1 src: "
    "/10.0.0.1:5000 dest: /10.0.0.2:50010",
    "081109 203519 145 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_1 "
    "terminating",
    "081109 203521 145 INFO dfs.DataNode$PacketResponder: Received block blk_1 of size 67108864 "
    "from /10.0.0.1",
]
ERROR = "081109 203530 150 WARN dfs.FSDataset: Unexpected error trying to delete block blk_1"


class FakeEmbedder:
    """Deterministic stand-in for MiniLM: a new text gets template 3's vector."""

    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = 0

    def embed(self, texts):
        self.calls += len(texts)
        return np.repeat(self.vectors[2:3], len(texts), axis=0)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("bundle")
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(4, 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    seqs = [[1, 2, 3]] * 60 + [[1, 4, 2]] * 15
    train = pl.DataFrame(
        {
            "template_ids": seqs,
            "gaps_s": [[0.0, 1.0, 2.0]] * len(seqs),
            "n_lines": [3] * len(seqs),
            "label": [0] * 60 + [1] * 15,
        },
        schema_overrides={"template_ids": pl.List(pl.Int32), "gaps_s": pl.List(pl.Float32)},
    )
    model = DriftSense(
        (np.array([1, 2, 3, 4]), vectors),
        d=16,
        layers=1,
        heads=2,
        ff=32,
        epochs=6,
        batch_size=16,
        lr=3e-3,
        log=None,
    ).fit(train, train, seed=0)
    export_onnx(model, out / "model.onnx")
    np.savez(out / "vectors.npz", ids=model.table.ids, vectors=model.table.vectors[2:])
    (out / "templates.json").write_text(json.dumps({str(k): v for k, v in TEMPLATES.items()}))
    normal_scores = np.sort(model.score(train.head(60)))
    threshold = float((normal_scores.max() + model.score(train.tail(15)).min()) / 2)
    (out / "calibration.json").write_text(
        json.dumps(
            {
                "alert_threshold": threshold,
                "alert_rule": "test",
                "conformal_alpha": 0.1,
                "conformal_threshold": float(normal_scores[-1]),
                "max_len": 128,
                "calibration_scores": normal_scores.tolist(),
            }
        )
    )
    # a tiny replay: block 1 is normal, block 2 contains the error line (same flow as the
    # trained anomaly [1, 4, 2]; replay sorts by time, so the error gets its 2nd timestamp)
    replay = [
        line.replace("blk_1", block)
        for block, session in (
            ("blk_1", NORMAL),
            ("blk_2", [NORMAL[0], ERROR.replace("203530", "203518"), NORMAL[1]]),
        )
        for line in session
    ]
    replay.sort(key=lambda line: line[:13])
    (out / "replay.log").write_text("\n".join(replay) + "\n")
    (out / "replay_labels.json").write_text(json.dumps({"blk_1": 0, "blk_2": 1}))
    return out, vectors


@pytest.fixture()
def client(bundle):
    path, vectors = bundle
    embedder = FakeEmbedder(vectors)
    with TestClient(create_app(path, embedder=embedder)) as c:
        c.embedder = embedder
        yield c


def test_mask_matches_training_masks():
    assert mask("Receiving block blk_-12 src: /10.0.0.1:50010") == (
        "Receiving block <BLK> src: /<IP>"
    )


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"]["templates_trained"] == 4


def test_score_normal_vs_error(client):
    normal = client.post("/score", json={"lines": NORMAL}).json()
    error = client.post("/score", json={"lines": [NORMAL[0], ERROR, NORMAL[1]]}).json()
    assert [line["template_id"] for line in normal["lines"]] == [1, 2, 3]
    assert normal["alert"] is False and error["alert"] is True
    assert error["score"] > normal["score"]
    assert 0 < normal["p_value"] <= 1 and error["p_value"] <= normal["p_value"]
    assert abs(sum(line["attention"] for line in error["lines"]) - 1) < 1e-3
    assert normal["lines"][2]["text"].startswith("Received block")  # header stripped
    assert len(error["top_lines"]) == 3


def test_timestamps_become_gaps_and_explicit_gaps_are_checked(client):
    ok = client.post("/score", json={"lines": NORMAL, "gaps_s": [0, 1, 2]})
    assert ok.status_code == 200
    bad = client.post("/score", json={"lines": NORMAL, "gaps_s": [0, 1]})
    assert bad.status_code == 422


def test_new_template_is_learned_once(client):
    reworded = "Got block blk_9 with size 1024 from /10.0.0.3"
    first = client.post("/score", json={"lines": [NORMAL[0], NORMAL[1], reworded]}).json()
    again = client.post("/score", json={"lines": [NORMAL[0], NORMAL[1], reworded]}).json()
    new = first["lines"][2]
    assert new["is_new_template"] and new["template_id"] >= NEW_ID_START
    assert first["n_new_templates"] == 1
    assert again["lines"][2]["template_id"] == new["template_id"]
    assert client.embedder.calls == 1  # embedded only the first time
    assert abs(first["score"] - again["score"]) < 1e-6
    listed = client.get("/templates").json()
    assert any(t["learned_online"] for t in listed) and len(listed) == 5


def test_rejects_empty_session(client):
    assert client.post("/score", json={"lines": []}).status_code == 422


def test_docs_page(client):
    assert client.get("/docs").status_code == 200
    assert "/score" in client.get("/openapi.json").json()["paths"]


def test_docs_example_request_is_valid(client):
    schema = client.get("/openapi.json").json()["components"]["schemas"]["ScoreRequest"]
    example = {
        name: prop["examples"][0]
        for name, prop in schema["properties"].items()
        if "examples" in prop
    }
    assert len(example["gaps_s"]) == len(example["lines"])
    assert client.post("/score", json=example).status_code == 200


def test_replay_info(client):
    assert client.get("/replay").json() == {"blocks": 2, "anomalies": 1, "lines": 6}


def test_live_stream_scores_every_block(client):
    events = []
    with client.websocket_connect("/ws/stream?speed=0&idle_s=5") as ws:
        while True:
            event = ws.receive_json()
            events.append(event)
            if event["type"] == "done":
                break
    final = {e["block_id"]: e for e in events if e["type"] == "session" and e["final"]}
    assert final["blk_1"]["alert"] is False and final["blk_2"]["alert"] is True
    assert final["blk_2"]["label"] == 1 and final["blk_2"]["n_lines"] == 3
    assert len(final["blk_2"]["lines"]) == 3 and final["blk_1"]["lines"] is None
    done = events[-1]
    assert done["true_alerts"] == 1 and done["false_alerts"] == 0 and done["recall"] == 1.0
    assert any(e["type"] == "tick" for e in events)


def test_simulated_updates_change_lines_but_not_blocks():
    import numpy as np

    from driftsense.serve.replay import simulate_update

    rng = np.random.default_rng(0)
    reworded = simulate_update(NORMAL[0], "reword", rng)
    assert reworded == [NORMAL[0].replace("Receiving block", "Getting block")]
    assert simulate_update(NORMAL[1], "reword", rng) == [NORMAL[1]]
    added = [simulate_update(NORMAL[0], "new_message", rng) for _ in range(200)]
    extra = [lines[1] for lines in added if len(lines) == 2]
    assert 10 < len(extra) < 80  # about 20%
    assert "Checksum verified for blk_1" in extra[0] and extra[0][:13] == NORMAL[0][:13]


def test_stream_with_a_monitor_sends_drift_checks(bundle, tmp_path):
    import shutil

    from driftsense.drift.monitor import DriftMonitor, Window

    path, vectors = bundle
    folder = tmp_path / "bundle"
    shutil.copytree(path, folder)
    rng = np.random.default_rng(0)
    reference = Window(30, 0, rng.normal(size=(20, 384)).astype(np.float32), rng.normal(size=20))
    monitor = DriftMonitor(sample_size=20).fit_reference(reference)
    monitor.thresholds = {"unknown_rate": 0.005, "mmd": 99.0, "score_ks": 1.0}
    monitor.save(folder, window=2)
    with TestClient(create_app(folder, embedder=FakeEmbedder(vectors))) as c:
        assert c.get("/health").json()["model"]["drift_monitor"] is True
        for drift, expect_alarm in (("none", False), ("reword", True)):
            events = []
            with c.websocket_connect(f"/ws/stream?speed=0&idle_s=5&drift={drift}") as ws:
                while not events or events[-1]["type"] != "done":
                    events.append(ws.receive_json())
            checks = [e for e in events if e["type"] == "drift"]
            assert checks and checks[0]["sessions"] == 2
            assert any(e["alarm"] for e in checks) is expect_alarm
            assert events[-1]["drift_checks"] == len(checks)
            assert (events[0]["type"] == "update") is (drift != "none")


def test_stream_rejects_an_unknown_drift(client):
    with pytest.raises(Exception):  # noqa: B017 - the socket is closed with a 1008 policy error
        with client.websocket_connect("/ws/stream?drift=bogus") as ws:
            ws.receive_json()


def test_session_tracker_groups_lines_by_block(bundle):
    from driftsense.serve.replay import SessionTracker
    from driftsense.serve.service import DriftSenseService

    tracker = SessionTracker(DriftSenseService(bundle[0]), {"blk_1": 0}, idle_s=1)
    for line in NORMAL:
        tracker.feed(line)
    assert len(tracker.sessions["blk_1"].lines) == 3
    tracker.feed(NORMAL[0].replace("203518", "203600").replace("blk_1", "blk_7"))
    provisional = tracker.due()  # blk_1 has been quiet for 39 s > 1 s
    assert [e["block_id"] for e in provisional] == ["blk_1"] and not provisional[0]["final"]
    assert tracker.due() == []  # nothing new to score


def test_dashboard_is_served_next_to_the_api(bundle, tmp_path):
    from fastapi.testclient import TestClient

    from driftsense.serve.app import create_app

    (tmp_path / "index.html").write_text("<!doctype html><title>DriftSense</title>")
    app = create_app(bundle[0], embedder=None, static_dir=tmp_path)
    with TestClient(app) as c:
        assert "DriftSense" in c.get("/").text
        assert c.get("/health").json()["status"] == "ok"  # API routes still win


def test_no_dashboard_without_a_build(bundle, tmp_path):
    from fastapi.testclient import TestClient

    from driftsense.serve.app import create_app

    with TestClient(create_app(bundle[0], embedder=None, static_dir=tmp_path)) as c:
        assert c.get("/").status_code == 404
        assert c.get("/health").status_code == 200


def test_demo_recording_drops_line_text_only_for_non_alerts():
    from driftsense.serve.record_demo import compact

    alert = {"type": "session", "alert": True, "top_lines": [1], "lines": [1, 2]}
    normal = {"type": "session", "alert": False, "top_lines": [1], "lines": None, "score": -9}
    assert compact(alert) == alert
    assert compact(normal) == {
        "type": "session",
        "alert": False,
        "top_lines": [],
        "lines": None,
        "score": -9,
    }
    assert compact({"type": "tick", "lines": 5}) == {"type": "tick", "lines": 5}
