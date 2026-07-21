from __future__ import annotations

import logging
import time
from pathlib import Path

from rag_qa.config import AppConfig
from rag_qa.data import store
from rag_qa.index.vector_store import VectorStore
from rag_qa.models.embedder import Embedder

logger = logging.getLogger(__name__)


def build(
    chunks_dir: str | Path,
    index_dir: str | Path,
    embedder_path: str,
    batch_size: int = 32,
    normalize: bool = True,
) -> Path:
    chunks = store.read_chunks(chunks_dir)
    if not chunks:
        raise ValueError(f"no chunks found in {chunks_dir} - run scripts/run_ingest.py first")

    embedder = Embedder.load(embedder_path)
    logger.info("embedding %d chunks with %s on %s", len(chunks), embedder_path, embedder.device)

    t0 = time.time()
    embeddings = embedder.encode_chunks(chunks, batch_size=batch_size)
    elapsed = time.time() - t0
    logger.info("embedded in %.1fs (%.1f chunks/s)", elapsed, len(chunks) / elapsed)

    vector_store = VectorStore(dim=embedder.dim, normalize=normalize)
    vector_store.add(embeddings, chunks)
    vector_store.save(index_dir)
    logger.info("wrote index with %d vectors (dim %d) to %s", len(vector_store), embedder.dim, index_dir)
    return Path(index_dir)


def run(cfg: AppConfig) -> str:
    if cfg.index is None:
        raise ValueError("config has no `index` section")
    path = build(
        chunks_dir=cfg.paths.processed_dir,
        index_dir=cfg.paths.index_dir,
        embedder_path=cfg.index.embedder_path,
        normalize=cfg.index.normalize,
    )
    return str(path)
