from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np

from rag_qa.data import store
from rag_qa.models.multimodal import CLIPEncoder

logger = logging.getLogger(__name__)

VECTORS_FILENAME = "image_vectors.npy"
CHUNKS_FILENAME = "image_chunks.pkl"
META_FILENAME = "image_meta.json"


class ImageIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list = []

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, embeddings: np.ndarray, chunks: list) -> None:
        self._vectors = np.vstack([self._vectors, embeddings]) if len(self._vectors) else embeddings
        self._chunks.extend(chunks)

    def search(self, query_emb: np.ndarray, top_k: int = 10) -> list[tuple]:
        if not self._chunks:
            return []
        q = np.asarray(query_emb, dtype=np.float32).reshape(1, -1)
        sims = (q @ self._vectors.T)[0]
        k = min(top_k, len(self._chunks))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self._chunks[i], float(sims[i])) for i in idx]

    def save(self, path: str | Path) -> str:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / VECTORS_FILENAME, self._vectors)
        with open(out / CHUNKS_FILENAME, "wb") as f:
            pickle.dump(self._chunks, f)
        with open(out / META_FILENAME, "w", encoding="utf-8") as f:
            json.dump({"dim": self.dim, "num_images": len(self._chunks)}, f, indent=2)
        return str(out)

    @classmethod
    def load(cls, path: str | Path) -> "ImageIndex":
        src = Path(path)
        with open(src / META_FILENAME, "r", encoding="utf-8") as f:
            meta = json.load(f)
        index = cls(dim=meta["dim"])
        index._vectors = np.load(src / VECTORS_FILENAME)
        with open(src / CHUNKS_FILENAME, "rb") as f:
            index._chunks = pickle.load(f)
        return index


def build(
    processed_dir: str,
    out_dir: str,
    clip_path: str,
    max_images: int | None = None,
    batch_size: int = 16,
) -> str:
    chunks = [c for c in store.read_chunks(processed_dir) if c.image_path]
    if max_images:
        chunks = chunks[:max_images]

    encoder = CLIPEncoder.load(clip_path)
    logger.info("embedding %d page images with CLIP", len(chunks))
    embeddings = encoder.encode_image([c.image_path for c in chunks], batch_size=batch_size)

    index = ImageIndex(dim=encoder.dim)
    index.add(embeddings, chunks)
    path = index.save(out_dir)
    logger.info("wrote image index with %d vectors (dim %d) to %s", len(index), encoder.dim, path)
    return path
