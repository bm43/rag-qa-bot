"""
    # local (CPU by default):
    python scripts/run_train.py --config configs/train_embedder.yaml
    python scripts/run_train.py --config configs/train_reranker.yaml \
                                --retriever checkpoints/bge-small-pm209 \
                                --index data/index-small

    # remote GPU via Modal, on a fraction of the data:
    python scripts/run_train.py --config configs/train_embedder.yaml \
                                --remote --fraction 0.1 --gpu A10G
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from rag_qa.config import load_config
from rag_qa.training import train_clip, train_embedder, train_reranker


def resolve_limit(cfg, fraction: float | None, limit: int | None) -> int | None:
    if limit is not None:
        return limit
    if fraction is None:
        return None
    if not 0.0 < fraction <= 1.0:
        raise SystemExit("--fraction must be in (0.0, 1.0]")
    train_jsonl = Path(cfg.paths.annotations_dir) / "train.jsonl"
    with open(train_jsonl, "r", encoding="utf-8") as f:
        total = sum(1 for line in f if line.strip())
    return max(1, int(fraction * total))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, help="use only the first N training examples")
    ap.add_argument("--fraction", type=float, help="use this fraction (0-1) of the training data")
    ap.add_argument("--retriever", help="reranker only: embedder used for mining negatives")
    ap.add_argument("--index", help="reranker only: index used for mining negatives")
    ap.add_argument("--remote", action="store_true", help="train on a GPU via Modal instead of locally")
    ap.add_argument("--gpu", default="A10G", help="remote only: Modal GPU type")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    if cfg.train is None:
        raise SystemExit("config has no `train` section")

    limit = resolve_limit(cfg, args.fraction, args.limit)
    if limit is not None:
        logging.info("training on %d examples (fraction=%s, limit=%s)", limit, args.fraction, args.limit)

    task = cfg.train.task
    if task == "reranker" and not (args.retriever and args.index):
        raise SystemExit("reranker training needs --retriever and --index for mining")

    if args.remote:
        try:
            from rag_qa.remote.modal_app import run_remote
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "--remote needs Modal: pip install -e '.[remote]' && modal token new"
            ) from exc
        out = run_remote(cfg, task, args.gpu, limit, args.retriever, args.index)
    elif task == "embedder":
        out = train_embedder.run(cfg, max_examples=limit)
    elif task == "reranker":
        out = train_reranker.run(cfg, args.retriever, args.index, max_examples=limit)
    elif task == "clip":
        out = train_clip.run(cfg, max_examples=limit)
    else:
        raise SystemExit(f"unsupported task: {task}")

    print(f"\nsaved checkpoint: {out}")


if __name__ == "__main__":
    main()
