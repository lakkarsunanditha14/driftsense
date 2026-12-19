"""Phase 5, Step P5.2: semantic template embeddings with MiniLM.

DeepLog and the count models treat templates as arbitrary IDs: template 4 has nothing in
common with template 6. But "Received block <BLK> of size <NUM>" and "Received block <BLK>
src ... of size <NUM>" mean nearly the same thing. A sentence-embedding model maps each
template to a 384-number "meaning vector", so similar messages get similar vectors.
This is what lets DriftSense cope with log messages that are reworded after a software
update (drift): a new wording lands close to the old one.

Steps:
1. Clean the template into plain words: split camelCase ("addStoredBlock" -> "add stored
   block"), turn placeholders into words (<BLK> -> "block id"), drop punctuation noise.
2. Embed with all-MiniLM-L6-v2 (22M parameters, CPU-friendly), L2-normalised.
3. Cache every vector by its text on disk, so each text is embedded only once, ever.

Run:
    uv run python -m driftsense.features.embeddings
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
PLACEHOLDERS = {
    "<BLK>": " block id ",
    "<IP>": " address ",
    "<PATH>": " file path ",
    "<NUM>": " number ",
    "<HEX>": " hex value ",  # BGL
    "<NODE>": " node ",  # BGL
    "<*>": " ",
}


def clean_template(template: str) -> str:
    """Turn a log template into plain, lower-case words for the language model."""
    text = template
    for placeholder, word in PLACEHOLDERS.items():
        text = text.replace(placeholder, word)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)  # camelCase -> camel Case
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)  # NameSystem stays split
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)  # punctuation -> space
    return re.sub(r"\s+", " ", text).strip().lower()


class TemplateEmbedder:
    """MiniLM embeddings with a persistent on-disk cache keyed by the cleaned text."""

    def __init__(self, cache_path: Path | None = None, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.cache_path = cache_path
        self._model = None
        self._cache: dict[str, np.ndarray] = {}
        if cache_path is not None and cache_path.exists():
            data = np.load(cache_path)
            self._cache = {key: data[key] for key in data.files}

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model.encode(
            texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)

    def embed(self, templates: list[str]) -> np.ndarray:
        """Return one L2-normalised vector per template (shape: n x 384)."""
        texts = [clean_template(t) for t in templates]
        missing = sorted({t for t in texts if self._key(t) not in self._cache})
        if missing:
            for text, vector in zip(missing, self._encode(missing), strict=True):
                self._cache[self._key(text)] = vector
            self._save()
        return np.stack([self._cache[self._key(t)] for t in texts])

    def _save(self) -> None:
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.cache_path, **self._cache)


def embed_template_file(templates_json: Path, embedder: TemplateEmbedder) -> tuple:
    """Embed every template of a parser output; row i belongs to template ids[i]."""
    templates = json.loads(templates_json.read_text(encoding="utf-8"))
    ids = sorted(int(k) for k in templates)
    vectors = embedder.embed([templates[str(i)]["template"] for i in ids])
    return np.array(ids, dtype=np.int64), vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed parsed log templates with MiniLM.")
    parser.add_argument("--templates", type=Path, default=Path("data/interim/hdfs_templates.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/hdfs_embeddings"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/minilm_cache.npz"))
    args = parser.parse_args()

    templates = json.loads(args.templates.read_text(encoding="utf-8"))
    ids, vectors = embed_template_file(args.templates, TemplateEmbedder(args.cache))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, ids=ids, vectors=vectors)
    print(f"Embedded {len(ids)} templates -> {args.output}.npz  (shape {vectors.shape})")

    # Show that the vectors capture meaning: each template's closest other template.
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -1)
    print("\nNearest neighbour of a few templates (cosine similarity):")
    for row in range(min(6, len(ids))):
        best = int(np.argmax(similarity[row]))
        print(
            f"  [{similarity[row, best]:.2f}] {templates[str(ids[row])]['template'][:55]}\n"
            f"         ~ {templates[str(ids[best])]['template'][:55]}"
        )


if __name__ == "__main__":
    main()
