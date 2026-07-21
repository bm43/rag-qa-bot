from __future__ import annotations

import logging

from rag_qa.config import AppConfig
from rag_qa.index.vector_store import VectorStore
from rag_qa.inference.generator import Generator
from rag_qa.inference.retriever import HybridRetriever
from rag_qa.models.embedder import Embedder
from rag_qa.models.reranker import Reranker
from rag_qa.schemas import Answer, RetrievedChunk

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker | None = None,
        generator: Generator | None = None,
        top_k_dense: int = 50,
        top_k_rerank: int = 8,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.top_k_dense = top_k_dense
        self.top_k_rerank = top_k_rerank

    @classmethod
    def from_config(cls, cfg: AppConfig) -> "RAGPipeline":
        if cfg.inference is None:
            raise ValueError("config has no `inference` section")

        embedder = Embedder.load(cfg.inference.embedder_path)
        store = VectorStore.load(cfg.paths.index_dir)
        if store.dim != embedder.dim:
            raise ValueError(
                f"index dim {store.dim} != embedder dim {embedder.dim}; rebuild the index"
            )
        retriever = HybridRetriever(embedder, store, hybrid_alpha=cfg.inference.hybrid_alpha)

        reranker = None
        if cfg.inference.reranker_path:
            try:
                reranker = Reranker.load(cfg.inference.reranker_path)
            except Exception as exc:
                logger.warning("reranker unavailable (%s); serving dense results", exc)

        return cls(
            retriever=retriever,
            reranker=reranker,
            generator=Generator(cfg.inference.generator_model),
            top_k_dense=cfg.inference.top_k_dense,
            top_k_rerank=cfg.inference.top_k_rerank,
        )

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        candidates = self.retriever.retrieve(query, top_k=self.top_k_dense)
        if self.reranker is not None:
            return self.reranker.rerank(query, candidates, top_k=self.top_k_rerank)
        return candidates[: self.top_k_rerank]

    def answer(self, query: str) -> Answer:
        context = self.retrieve(query)
        if self.generator is None:
            return Answer(query=query, text="", citations=context)
        return self.generator.generate(query, context)
