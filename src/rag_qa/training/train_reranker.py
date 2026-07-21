from __future__ import annotations

import logging

from sentence_transformers import InputExample
from torch.utils.data import DataLoader

from rag_qa.config import AppConfig
from rag_qa.data import store
from rag_qa.data.annotate import load_annotations
from rag_qa.data.hard_negatives import mine_hard_negatives
from rag_qa.index.vector_store import VectorStore
from rag_qa.inference.retriever import HybridRetriever
from rag_qa.models.embedder import Embedder
from rag_qa.models.reranker import Reranker

logger = logging.getLogger(__name__)


def run(cfg: AppConfig, retriever_path: str, index_dir: str, max_examples: int | None = None) -> str:
    if cfg.train is None:
        raise ValueError("config has no `train` section")

    chunks = store.read_chunks(cfg.paths.processed_dir)
    chunks_by_id = {c.chunk_id: c for c in chunks}
    examples = load_annotations(f"{cfg.paths.annotations_dir}/train.jsonl", chunks_by_id)
    if max_examples:
        examples = examples[:max_examples]

    logger.info("mining negatives for %d examples", len(examples))
    embedder = Embedder.load(retriever_path)
    retriever = HybridRetriever(embedder, VectorStore.load(index_dir), hybrid_alpha=1.0)
    examples = mine_hard_negatives(
        examples, retriever, num_negatives=cfg.train.num_hard_negatives
    )
    del embedder, retriever

    train_samples = []
    for ex in examples:
        train_samples.append(InputExample(texts=[ex.query, ex.positive.text], label=1.0))
        for neg in ex.negatives:
            train_samples.append(InputExample(texts=[ex.query, neg.text], label=0.0))
    logger.info("built %d labelled pairs", len(train_samples))

    loader = DataLoader(train_samples, shuffle=True, batch_size=cfg.train.batch_size)
    reranker = Reranker(cfg.train.base_model, max_length=cfg.train.max_seq_len)
    reranker.model.fit(
        train_dataloader=loader,
        epochs=cfg.train.epochs,
        warmup_steps=int(0.1 * len(loader) * cfg.train.epochs),
        optimizer_params={"lr": cfg.train.lr},
        output_path=cfg.train.output_dir,
        show_progress_bar=True,
    )
    logger.info("saved reranker to %s", cfg.train.output_dir)
    return cfg.train.output_dir
