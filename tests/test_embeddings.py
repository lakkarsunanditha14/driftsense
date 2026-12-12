import numpy as np

from driftsense.features.embeddings import TemplateEmbedder, clean_template


def test_clean_template_makes_plain_words():
    assert (
        clean_template("BLOCK* NameSystem.addStoredBlock: blockMap updated: <IP> is added")
        == "block name system add stored block block map updated address is added"
    )
    assert clean_template("Received block <BLK> of size <NUM>") == (
        "received block block id of size number"
    )


class FakeEmbedder(TemplateEmbedder):
    """Same caching logic, but no model download: vectors from a hash of the text."""

    calls = 0

    def _encode(self, texts):
        FakeEmbedder.calls += len(texts)
        rng = [np.random.default_rng(abs(hash(t)) % 2**32) for t in texts]
        v = np.stack([r.normal(size=8) for r in rng]).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_cache_embeds_each_text_once(tmp_path):
    cache = tmp_path / "cache.npz"
    first = FakeEmbedder(cache).embed(["Receiving block <BLK>", "Served block <BLK>"])
    assert FakeEmbedder.calls == 2
    again = FakeEmbedder(cache).embed(["Served block <BLK>", "Receiving block <BLK>"])
    assert FakeEmbedder.calls == 2  # loaded from disk, nothing re-embedded
    assert np.allclose(again[1], first[0])
