from __future__ import annotations

import argparse
import logging
import statistics
import sys

from rag_qa.config import load_config
from rag_qa.data import store
from rag_qa.data.chunking import chunk_document, chunk_pm209_document
from rag_qa.data.ingest import ingest_directory, load_pm209


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--limit", type=int, help="keep only the first N documents (smoke test)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    cfg = load_config(args.config)

    if cfg.data.dataset == "pm209":
        documents = load_pm209(
            cfg.data.pm209_root,
            splits=tuple(cfg.data.splits),
            manual_ids=set(cfg.data.manuals) or None,
        )
        chunker = lambda d: chunk_pm209_document(d, max_words=cfg.data.max_chunk_words)  # noqa: E731
    else:
        documents = ingest_directory(cfg.paths.raw_dir, cfg.data.ocr_enabled)
        chunker = lambda d: chunk_document(  # noqa: E731
            d, chunk_size=cfg.data.chunk_size, overlap=cfg.data.chunk_overlap
        )

    if not documents:
        print("no documents ingested - check pm209_root / manuals in the config", file=sys.stderr)
        raise SystemExit(1)

    if args.limit:
        documents = documents[: args.limit]

    chunks = [c for d in documents for c in chunker(d)]

    doc_path = store.write_documents(documents, cfg.paths.processed_dir)
    chunk_path = store.write_chunks(chunks, cfg.paths.processed_dir)

    words = [len(c.text.split()) for c in chunks]
    multi = sum(1 for c in chunks if c.metadata.get("num_chunks", 1) > 1)
    print(f"\ndocuments : {len(documents):>6}  -> {doc_path}")
    print(f"chunks    : {len(chunks):>6}  -> {chunk_path}")
    print(f"words/chunk: mean {statistics.mean(words):.0f}  median {statistics.median(words):.0f}"
          f"  max {max(words)}")
    print(f"pages split into >1 chunk: {multi}")


if __name__ == "__main__":
    main()
