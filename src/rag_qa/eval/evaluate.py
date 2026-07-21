from __future__ import annotations

import json
import logging
from pathlib import Path

from rag_qa.eval import metrics

logger = logging.getLogger(__name__)

DEFAULT_KS = (1, 5, 10)


def load_eval_rows(path: str | Path) -> list[dict]:
    """Read a label JSONL into {query, positive_chunk_id} rows."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def aggregate(
    ranked_per_query: list[list[str]],
    relevant_per_query: list[set[str]],
    ks: tuple[int, ...] = DEFAULT_KS,
) -> dict[str, float]:
    """Average the metric suite over all queries."""
    if not ranked_per_query:
        return {}
    n = len(ranked_per_query)
    report: dict[str, float] = {}
    for k in ks:
        report[f"recall@{k}"] = sum(
            metrics.recall_at_k(r, rel, k) for r, rel in zip(ranked_per_query, relevant_per_query)
        ) / n
        report[f"ndcg@{k}"] = sum(
            metrics.ndcg_at_k(r, rel, k) for r, rel in zip(ranked_per_query, relevant_per_query)
        ) / n
    report["mrr"] = sum(
        metrics.mrr(r, rel) for r, rel in zip(ranked_per_query, relevant_per_query)
    ) / n
    report["map"] = sum(
        metrics.average_precision(r, rel)
        for r, rel in zip(ranked_per_query, relevant_per_query)
    ) / n
    report["num_queries"] = n
    return report


def evaluate_retriever(
    retriever,
    rows: list[dict],
    ks: tuple[int, ...] = DEFAULT_KS,
    top_k: int = 50,
    batch_size: int = 256,
    reranker=None,
    rerank_top_k: int = 10,
) -> dict[str, float]:
    """Evaluate a retriever (optionally followed by a reranker) over labelled rows."""
    ranked_per_query: list[list[str]] = []
    relevant_per_query: list[set[str]] = []

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        queries = [r["query"] for r in batch]
        results = retriever.retrieve_batch(queries, top_k=top_k)

        for row, candidates in zip(batch, results):
            if reranker is not None:
                # Rerank the head, keep the dense tail beneath it: the cross-encoder only
                # reorders what it sees, so metrics at k > rerank_top_k still need a tail.
                head = reranker.rerank(row["query"], candidates[:top_k], top_k=rerank_top_k)
                head_ids = {c.chunk.chunk_id for c in head}
                tail = [c for c in candidates if c.chunk.chunk_id not in head_ids]
                candidates = head + tail
            ranked_per_query.append([c.chunk.chunk_id for c in candidates])
            relevant_per_query.append({row["positive_chunk_id"]})

        if start and start % (batch_size * 4) == 0:
            logger.info("  evaluated %d/%d queries", start, len(rows))

    return aggregate(ranked_per_query, relevant_per_query, ks)


def format_report(name: str, report: dict[str, float]) -> str:
    """One-line summary for logs and the README results table."""
    parts = [f"{k}={v:.4f}" for k, v in report.items() if k != "num_queries"]
    return f"{name:<28} n={int(report.get('num_queries', 0)):<6} " + "  ".join(parts)
