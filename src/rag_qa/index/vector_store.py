from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from rag_qa.schemas import Chunk

VECTORS_FILENAME = "vectors.npy"
INDEX_FILENAME = "index.faiss"
CHUNKS_FILENAME = "chunks.pkl"
META_FILENAME = "meta.json"


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class VectorStore:
    def __init__(self, dim: int, backend: str = "numpy", normalize: bool = True):
        if backend not in ("numpy", "faiss"):
            raise NotImplementedError(f"backend {backend!r} not supported")
        self.dim = dim
        self.backend = backend
        self.normalize = normalize
        self._chunks: list[Chunk] = []
        self._by_id: dict[str, Chunk] | None = None
        self._vectors: np.ndarray = np.zeros((0, dim), dtype=np.float32)
        self._faiss_index = None
        if backend == "faiss":
            import faiss

            self._faiss_index = faiss.IndexFlatIP(dim)

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    def get(self, chunk_id: str) -> Chunk | None:
        if self._by_id is None:
            self._by_id = {c.chunk_id: c for c in self._chunks}
        return self._by_id.get(chunk_id)

    def add(self, embeddings: np.ndarray, chunks: list[Chunk]) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"embeddings ({len(embeddings)}) and chunks ({len(chunks)}) must align"
            )
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {embeddings.shape[1]}")

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        if self.normalize:
            vectors = l2_normalize(vectors)

        if self.backend == "faiss":
            self._faiss_index.add(vectors)
        self._vectors = np.vstack([self._vectors, vectors]) if len(self._vectors) else vectors
        self._chunks.extend(chunks)
        self._by_id = None

    def search(self, query_emb: np.ndarray, top_k: int = 50) -> list[tuple[Chunk, float]]:
        results = self.search_batch(np.asarray(query_emb).reshape(1, -1), top_k)
        return results[0] if results else []

    def search_batch(
        self, query_embs: np.ndarray, top_k: int = 50
    ) -> list[list[tuple[Chunk, float]]]:
        if not self._chunks:
            return [[] for _ in range(len(query_embs))]

        queries = np.ascontiguousarray(query_embs, dtype=np.float32).reshape(-1, self.dim)
        if self.normalize:
            queries = l2_normalize(queries)
        k = min(top_k, len(self._chunks))

        if self.backend == "faiss":
            scores, indices = self._faiss_index.search(queries, k)
        else:
            sims = queries @ self._vectors.T
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k] if k < sims.shape[1] else (
                np.tile(np.arange(sims.shape[1]), (sims.shape[0], 1))
            )
            part_scores = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-part_scores, axis=1)
            indices = np.take_along_axis(part, order, axis=1)
            scores = np.take_along_axis(part_scores, order, axis=1)

        return [
            [
                (self._chunks[idx], float(score))
                for idx, score in zip(row_idx, row_scores)
                if idx != -1
            ]
            for row_idx, row_scores in zip(indices, scores)
        ]

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / VECTORS_FILENAME, self._vectors)
        if self.backend == "faiss":
            import faiss

            faiss.write_index(self._faiss_index, str(out / INDEX_FILENAME))
        with open(out / CHUNKS_FILENAME, "wb") as f:
            pickle.dump(self._chunks, f)
        with open(out / META_FILENAME, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dim": self.dim,
                    "backend": self.backend,
                    "normalize": self.normalize,
                    "num_vectors": len(self._chunks),
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        src = Path(path)
        with open(src / META_FILENAME, "r", encoding="utf-8") as f:
            meta = json.load(f)

        store = cls(dim=meta["dim"], backend=meta["backend"], normalize=meta["normalize"])
        store._vectors = np.load(src / VECTORS_FILENAME)
        with open(src / CHUNKS_FILENAME, "rb") as f:
            store._chunks = pickle.load(f)
        store._by_id = None

        if store.backend == "faiss":
            import faiss

            store._faiss_index = faiss.read_index(str(src / INDEX_FILENAME))

        if len(store._vectors) != len(store._chunks):
            raise ValueError(
                f"corrupt index: {len(store._vectors)} vectors vs {len(store._chunks)} chunks"
            )
        return store
