"""
    python scripts/run_eval.py --split test
    python scripts/run_eval.py --split test --embedder checkpoints/bge-small-domain \
                               --index data/index-finetuned --tag fine-tuned
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from rag_qa.eval.evaluate import evaluate_retriever, format_report, load_eval_rows
from rag_qa.index.vector_store import VectorStore
from rag_qa.inference.retriever import HybridRetriever
from rag_qa.models.embedder import Embedder

RESULTS_PATH = Path("results/results.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--embedder", default="BAAI/bge-m3")
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--reranker", help="path to a cross-encoder checkpoint")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--rerank-top-k", type=int, default=10)
    ap.add_argument("--limit", type=int, help="evaluate only the first N queries")
    ap.add_argument("--tag", default="baseline", help="label for the results file")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    rows = load_eval_rows(f"{args.annotations}/{args.split}.jsonl")
    if args.limit:
        rows = rows[: args.limit]

    embedder = Embedder.load(args.embedder)
    store = VectorStore.load(args.index)
    if store.dim != embedder.dim:
        raise SystemExit(
            f"index dim {store.dim} != embedder dim {embedder.dim} - the index was built "
            f"with a different model. Rebuild it with {args.embedder}."
        )
    retriever = HybridRetriever(embedder, store, hybrid_alpha=1.0)

    reranker = None
    if args.reranker:
        from rag_qa.models.reranker import Reranker

        reranker = Reranker.load(args.reranker)

    print(f"\nevaluating {len(rows)} {args.split} queries against {len(store)} chunks")
    report = evaluate_retriever(
        retriever, rows, top_k=args.top_k, reranker=reranker, rerank_top_k=args.rerank_top_k
    )

    print()
    print(format_report(args.tag, report))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "tag": args.tag, "split": args.split, "embedder": args.embedder,
            "reranker": args.reranker, "corpus_size": len(store), **report,
        }) + "\n")
    print(f"\nappended to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
