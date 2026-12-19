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
