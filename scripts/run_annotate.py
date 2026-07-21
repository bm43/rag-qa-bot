from __future__ import annotations

import argparse
import logging

from rag_qa.config import load_config
from rag_qa.data import store
from rag_qa.data.annotate import derive_labels, validate_annotations, write_labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    chunks = store.read_chunks(cfg.paths.processed_dir)
    chunks_by_id = {c.chunk_id: c for c in chunks}
    print(f"loaded {len(chunks)} chunks")

    labels = derive_labels(cfg.data.pm209_root, chunks, splits=tuple(cfg.data.splits))
    paths = write_labels(labels, cfg.paths.annotations_dir)

    print()
    for path in paths:
        issues = validate_annotations(path, chunks_by_id)
        n = sum(1 for _ in open(path, encoding="utf-8"))
        status = "ok" if not issues else f"{len(issues)} ISSUES"
        print(f"  {path}  {n:>6} labels  [{status}]")
        for issue in issues[:5]:
            print(f"      {issue}")


if __name__ == "__main__":
    main()
