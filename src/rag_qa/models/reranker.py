from __future__ import annotations

import numpy as np

from rag_qa.schemas import Chunk, RetrievedChunk

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class Reranker:
    def __init__(
        self,
        model_name_or_path: str = DEFAULT_MODEL,
        device: str | None = None,
        max_length: int = 512,
    ):
        from sentence_transformers import CrossEncoder

        from rag_qa.models.embedder import resolve_device

        self.model_name_or_path = model_name_or_path
        self.device = resolve_device(device)
        self.max_length = max_length
        self.model = CrossEncoder(
            model_name_or_path, num_labels=1, max_length=max_length, device=self.device
        )

    def score(self, query: str, chunks: list[Chunk], batch_size: int = 32) -> list[float]:
        if not chunks:
            return []
        pairs = [(query, c.text) for c in chunks]
        scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        return np.asarray(scores).reshape(-1).tolist()

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int = 8
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        scores = self.score(query, [c.chunk for c in candidates])
        reranked = [
            RetrievedChunk(chunk=c.chunk, score=float(s), stage="reranked")
            for c, s in zip(candidates, scores)
        ]
        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:top_k]

    def save(self, path: str) -> None:
        self.model.save(path)

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "Reranker":
        return cls(model_name_or_path=path, device=device)
