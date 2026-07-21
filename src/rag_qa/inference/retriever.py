from __future__ import annotations

from rag_qa.index.vector_store import VectorStore
from rag_qa.models.embedder import Embedder
from rag_qa.schemas import RetrievedChunk


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi - lo < 1e-9:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        bm25=None,
        bm25_chunk_ids: list[str] | None = None,
        hybrid_alpha: float = 1.0,
    ):
        self.embedder = embedder
        self.store = store
        self.bm25 = bm25
        self.bm25_chunk_ids = bm25_chunk_ids or []
        self.hybrid_alpha = hybrid_alpha

    def retrieve(self, query: str, top_k: int = 50) -> list[RetrievedChunk]:
        return self.retrieve_batch([query], top_k)[0]

    def retrieve_batch(self, queries: list[str], top_k: int = 50) -> list[list[RetrievedChunk]]:
        query_embeddings = self.embedder.encode_queries(queries)
        dense_batch = self.store.search_batch(query_embeddings, top_k=top_k)
        results: list[list[RetrievedChunk]] = []

        for query, dense in zip(queries, dense_batch):
            if self.bm25 is None or self.hybrid_alpha >= 1.0:
                results.append(
                    [RetrievedChunk(chunk=c, score=s, stage="dense") for c, s in dense]
                )
                continue

            chunk_by_id = {c.chunk_id: c for c, _ in dense}
            dense_scores = {c.chunk_id: s for c, s in dense}
            sparse_scores = self._bm25_scores(query, top_k)
            for chunk_id in sparse_scores:
                if chunk_id not in chunk_by_id:
                    chunk_by_id[chunk_id] = self.store.get(chunk_id)

            dense_norm = _min_max_normalize(dense_scores)
            sparse_norm = _min_max_normalize(sparse_scores)
            alpha = self.hybrid_alpha

            fused = {
                chunk_id: alpha * dense_norm.get(chunk_id, 0.0)
                + (1 - alpha) * sparse_norm.get(chunk_id, 0.0)
                for chunk_id in set(dense_norm) | set(sparse_norm)
            }
            ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            results.append(
                [
                    RetrievedChunk(chunk=chunk_by_id[cid], score=score, stage="hybrid")
                    for cid, score in ranked
                    if chunk_by_id.get(cid) is not None
                ]
            )
        return results

    def _bm25_scores(self, query: str, top_k: int) -> dict[str, float]:
        scores = self.bm25.get_scores(query.lower().split())
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return {self.bm25_chunk_ids[i]: float(scores[i]) for i in top_idx if scores[i] > 0}
