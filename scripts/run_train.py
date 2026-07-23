"""
    python scripts/run_train.py --config configs/train_embedder.yaml
    python scripts/run_train.py --config configs/train_reranker.yaml \
                                --retriever checkpoints/bge-small-pm209 \
                                --index data/index-small
"""

from __future__ import annotations

import argparse
import logging

from rag_qa.config import load_config
from rag_qa.training import train_clip, train_embedder, train_reranker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, help="use only the first N training examples")
    ap.add_argument("--retriever", help="reranker only: embedder used for mining negatives")
    ap.add_argument("--index", help="reranker only: index used for mining negatives")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    if cfg.train is None:
        raise SystemExit("config has no `train` section")

    if cfg.train.task == "embedder":
        out = train_embedder.run(cfg, max_examples=args.limit)
    elif cfg.train.task == "reranker":
        if not (args.retriever and args.index):
            raise SystemExit("reranker training needs --retriever and --index for mining")
        out = train_reranker.run(cfg, args.retriever, args.index, max_examples=args.limit)
    elif cfg.train.task == "clip":
        out = train_clip.run(cfg, max_examples=args.limit)
    else:
        raise SystemExit(f"unsupported task: {cfg.train.task}")

    print(f"\nsaved checkpoint: {out}")


if __name__ == "__main__":
    main()
