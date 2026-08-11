from __future__ import annotations

import json
import logging
from pathlib import Path

from torch.utils.data import DataLoader

from rag_qa.config import AppConfig
from rag_qa.data import store
from rag_qa.data.annotate import load_annotations
from rag_qa.data.dataset import NoDuplicatesBatchSampler, PairDataset, pair_collate
from rag_qa.data.hard_negatives import mine_hard_negatives
from rag_qa.index.vector_store import VectorStore
from rag_qa.inference.retriever import HybridRetriever
from rag_qa.models.embedder import Embedder
from rag_qa.training.trainer import BiEncoderTrainer

logger = logging.getLogger(__name__)


def _save_cached_negatives(path: Path, examples) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([[n.chunk_id for n in e.negatives] for e in examples], f)
    logger.info("cached mined negatives to %s", path)


def _load_cached_negatives(path: Path, chunks_by_id: dict):
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    resolved = []
    for row in rows:
        chunks = [chunks_by_id[c] for c in row if c in chunks_by_id]
        if len(chunks) != len(row):
            logger.warning("cached negatives reference unknown chunks; re-mining")
            return None
        resolved.append(chunks)
    return resolved


def run(cfg: AppConfig, max_examples: int | None = None) -> str:
    if cfg.train is None:
        raise ValueError("config has no `train` section")

    chunks = store.read_chunks(cfg.paths.processed_dir)
    chunks_by_id = {c.chunk_id: c for c in chunks}
    examples = load_annotations(f"{cfg.paths.annotations_dir}/train.jsonl", chunks_by_id)
    if max_examples:
        examples = examples[:max_examples]
    logger.info("loaded %d training examples over %d chunks", len(examples), len(chunks))

    if cfg.train.num_hard_negatives > 0:
        cache = Path(cfg.paths.annotations_dir) / "train_mined.json"
        cached = _load_cached_negatives(cache, chunks_by_id) if cache.exists() else None

        if cached and len(cached) == len(examples):
            logger.info("reusing cached hard negatives from %s", cache)
            for example, negatives in zip(examples, cached):
                example.negatives = negatives
        else:
            logger.info("mining hard negatives against the existing index...")
            base = Embedder.load(cfg.train.base_model, device=cfg.train.device)
            vector_store = VectorStore.load(cfg.paths.index_dir)
            if vector_store.dim != base.dim:
                raise ValueError(
                    f"index dim {vector_store.dim} != model dim {base.dim}. Rebuild the "
                    f"index with {cfg.train.base_model} before mining."
                )
            retriever = HybridRetriever(base, vector_store, hybrid_alpha=1.0)
            examples = mine_hard_negatives(
                examples, retriever, num_negatives=max(cfg.train.num_hard_negatives, 4)
            )
            _save_cached_negatives(cache, examples)
            del base, vector_store, retriever

        for example in examples:
            example.negatives = example.negatives[: cfg.train.num_hard_negatives]

    dataset = PairDataset(examples, num_negatives=cfg.train.num_hard_negatives)
    loader = DataLoader(
        dataset,
        batch_sampler=NoDuplicatesBatchSampler(examples, cfg.train.batch_size),
        collate_fn=pair_collate,
    )

    model = Embedder(cfg.train.base_model, device=cfg.train.device)
    model.model.max_seq_length = cfg.train.max_seq_len
    trainer = BiEncoderTrainer(model.model, lr=cfg.train.lr)
    logger.info(
        "training %s: %d batches/epoch x %d epochs on %s",
        cfg.train.base_model, len(loader), cfg.train.epochs, model.device,
    )
    trainer.fit(loader, epochs=cfg.train.epochs)
    return trainer.save(cfg.train.output_dir)
