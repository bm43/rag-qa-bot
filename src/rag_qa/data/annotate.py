"""
PM209 QA pairs -> retrieval labels (query -> positive chunk).

question  ->  answer.relevant (region ids)  ->  chunk containing those regions

ingestion recorded region_ids on every chunk.

Output format (JSONL), one row per query:
    {"query": "...", "positive_chunk_id": "...", "negative_chunk_ids": [], "split": "val"}
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

from rag_qa.schemas import Chunk, TrainingExample

logger = logging.getLogger(__name__)

ANNOTATION_FILENAMES = {"train": "train.jsonl", "val": "val.jsonl", "test": "test.jsonl"}


def build_region_to_chunk(chunks: list[Chunk]) -> dict[str, str]:
    """Map every region id to the chunk that contains it."""
    mapping: dict[str, str] = {}
    for chunk in chunks:
        for region_id in chunk.metadata.get("region_ids", []):
            mapping[region_id] = chunk.chunk_id
    return mapping


def derive_labels(
    pm209_root: str | Path,
    chunks: list[Chunk],
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, list[dict]]:
    """Convert PM209 QA data into retrieval labels, grouped by split.

    Drops any QA whose relevant regions resolve to no chunk (a question answered purely
    from a figure or table cell that carries no OCR text) or to more than one chunk (an
    oversized page that was split). Both are counted and logged rather than silently
    ignored, because a shrinking label set is the kind of thing that quietly wrecks eval.
    """
    root = Path(pm209_root)
    region_to_chunk = build_region_to_chunk(chunks)
    labels: dict[str, list[dict]] = {s: [] for s in splits}
    stats: Counter = Counter()
    # PM209 occasionally asks the same question twice about the same page. Kept once:
    # duplicates oversample in training and double-count in eval.
    seen: set[tuple[str, str]] = set()

    for split in splits:
        path = root / "data" / f"{split}.jsonl"
        if not path.exists():
            logger.warning("missing split file: %s", path)
            continue

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                for qa in record.get("qa_data") or []:
                    stats["total"] += 1
                    question = (qa.get("question") or {}).get("text", "").strip()
                    relevant = (qa.get("answer") or {}).get("relevant") or []
                    if not question:
                        stats["no_question"] += 1
                        continue

                    hit_chunks = {
                        region_to_chunk[r] for r in relevant if r in region_to_chunk
                    }
                    if not hit_chunks:
                        # Answer came from a figure/table region with no OCR text, so no
                        # indexed chunk can ever satisfy it — unanswerable by retrieval.
                        stats["no_textual_evidence"] += 1
                        continue
                    if len(hit_chunks) > 1:
                        stats["spans_multiple_chunks"] += 1
                        continue

                    positive = next(iter(hit_chunks))
                    if (question, positive) in seen:
                        stats["duplicate"] += 1
                        continue
                    seen.add((question, positive))

                    labels[split].append(
                        {
                            "query": question,
                            "positive_chunk_id": positive,
                            "negative_chunk_ids": [],
                            "split": split,
                        }
                    )
                    stats["kept"] += 1

    logger.info("label derivation: %s", dict(stats))
    for split in splits:
        logger.info("  %-5s %d labels", split, len(labels[split]))
    return labels


def write_labels(labels: dict[str, list[dict]], out_dir: str | Path) -> list[Path]:
    """Write one JSONL per split into `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for split, rows in labels.items():
        path = out / ANNOTATION_FILENAMES.get(split, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        written.append(path)
    return written


def load_annotations(
    path: str | Path, chunks_by_id: dict[str, Chunk]
) -> list[TrainingExample]:
    """Read a label JSONL and resolve chunk ids into `TrainingExample`s."""
    examples: list[TrainingExample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            positive = chunks_by_id.get(row["positive_chunk_id"])
            if positive is None:
                continue  # validate_annotations reports these; don't crash mid-load
            examples.append(
                TrainingExample(
                    query=row["query"],
                    positive=positive,
                    negatives=[
                        chunks_by_id[n]
                        for n in row.get("negative_chunk_ids", [])
                        if n in chunks_by_id
                    ],
                )
            )
    return examples


def validate_annotations(path: str | Path, chunks_by_id: dict[str, Chunk]) -> list[str]:
    """Return human-readable issues: dangling ids, empty queries, duplicates.

    Run this before training or eval. A positive whose chunk is absent from the index is
    unretrievable by construction, so it silently drags every metric down and looks like
    a bad model rather than a bad label.
    """
    issues: list[str] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            row = json.loads(line)
            if not row.get("query", "").strip():
                issues.append(f"line {i}: empty query")
            if row["positive_chunk_id"] not in chunks_by_id:
                issues.append(f"line {i}: dangling positive {row['positive_chunk_id']}")
            key = (row["query"], row["positive_chunk_id"])
            if key in seen:
                issues.append(f"line {i}: duplicate query/positive pair")
            seen.add(key)
    return issues
