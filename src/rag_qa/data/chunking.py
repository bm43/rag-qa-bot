"""
Chunking: Document into list of chunks sized for the encoder context window.

Text documents are split with overlap; image documents pass through as a single
chunk (the whole schematic) carrying any OCR'd text.

units = words, not tokens
"""

from __future__ import annotations

import re

from rag_qa.schemas import Chunk, Document, Modality

# English averages ~1.3 subword tokens per word. Used to convert a token budget into the
# word budget this module counts in.
WORDS_PER_TOKEN_RATIO = 1.3

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def chunk_document(doc: Document, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Split one document into retrievable chunks."""
    if doc.modality == Modality.IMAGE:
        return [_image_chunk(doc)]
    return _split_text(doc, chunk_size, overlap)


def max_safe_chunk_size(model_max_tokens: int) -> int:
    """Largest word-count chunk that fits `model_max_tokens` without truncation.

    An upper bound only. BGE-M3's 8192-token window makes this ~6300 words, far above
    the chunk sizes we actually want — see the module docstring on why we stay small.
    Useful as an assertion when swapping in a shorter-context encoder.
    """
    return int(model_max_tokens / WORDS_PER_TOKEN_RATIO)


def _split_sentences(text: str) -> list[str]:
    """Split on sentence-terminating punctuation followed by whitespace."""
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]


def _hard_split(words: list[str], chunk_size: int) -> list[list[str]]:
    """Fallback for a single sentence longer than `chunk_size` (tables, spec dumps).

    Without this a long sentence could never be packed and would stall the loop.
    """
    return [words[i : i + chunk_size] for i in range(0, len(words), chunk_size)]


def _split_text(doc: Document, chunk_size: int, overlap: int) -> list[Chunk]:
    """Greedily pack whole sentences into windows of ~`chunk_size` words.

    Consecutive chunks share ~`overlap` words carried over as whole trailing sentences,
    so a fact spanning a chunk boundary survives intact in at least one chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        # Otherwise the carried-over tail refills the window and the loop never advances.
        raise ValueError(f"overlap ({overlap}) must be smaller than chunk_size ({chunk_size})")

    text = doc.text.strip()
    if not text:
        return []

    # Pre-split oversized sentences so every unit is guaranteed to fit a window.
    units: list[list[str]] = []
    for sentence in _split_sentences(text):
        words = sentence.split()
        if len(words) > chunk_size:
            units.extend(_hard_split(words, chunk_size))
        else:
            units.append(words)

    chunks: list[Chunk] = []
    current: list[list[str]] = []
    current_len = 0

    def flush() -> None:
        if current:
            chunks.append(_make_chunk(doc, len(chunks), current))

    for unit in units:
        if current_len + len(unit) > chunk_size and current:
            flush()
            current, current_len = _overlap_tail(current, overlap)
        current.append(unit)
        current_len += len(unit)

    flush()
    return chunks


def _overlap_tail(units: list[list[str]], overlap: int) -> tuple[list[list[str]], int]:
    """Return the trailing whole sentences totaling up to `overlap` words."""
    tail: list[list[str]] = []
    total = 0
    for unit in reversed(units):
        if total + len(unit) > overlap:
            break
        tail.insert(0, unit)
        total += len(unit)
    return tail, total


def _make_chunk(doc: Document, seq: int, units: list[list[str]]) -> Chunk:
    return Chunk(
        chunk_id=f"{doc.doc_id}::c{seq}",
        doc_id=doc.doc_id,
        text=" ".join(" ".join(unit) for unit in units),
        modality=Modality.TEXT,
        metadata=dict(doc.metadata),
    )


def chunk_pm209_document(doc: Document, max_words: int = 800) -> list[Chunk]:
    """Chunk a PM209 page along its emit-unit boundaries.

    PM209 pages are the retrieval unit (median 225 words, p90 373, max 742 observed), so
    in practice this returns exactly ONE chunk per page and the page<->label mapping stays
    1:1. `max_words` is a safety valve for unusually long pages, not a target.

    Splitting happens only *between* units, never inside one, which guarantees a
    reconstructed table row is never cut in half. Each chunk records the region ids it
    covers, so `annotate.py` can map a QA pair's `answer.relevant` region ids straight to
    the chunk containing them without re-parsing the source JSONL.
    """
    units = doc.metadata.get("units")
    if not units:
        # Not a PM209 document (or a page with no text) — fall back to generic chunking.
        return chunk_document(doc, chunk_size=max_words)

    groups: list[list[dict]] = []
    current: list[dict] = []
    current_len = 0

    for unit in units:
        unit_len = len(unit["text"].split())
        if current and current_len + unit_len > max_words:
            groups.append(current)
            current, current_len = [], 0
        current.append(unit)
        current_len += unit_len
    if current:
        groups.append(current)

    chunks: list[Chunk] = []
    for seq, group in enumerate(groups):
        region_ids = [rid for u in group for rid in u["region_ids"]]
        metadata = {k: v for k, v in doc.metadata.items() if k not in ("units", "regions")}
        metadata["region_ids"] = region_ids
        metadata["chunk_seq"] = seq
        metadata["num_chunks"] = len(groups)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::c{seq}",
                doc_id=doc.doc_id,
                text="\n".join(u["text"] for u in group),
                modality=Modality.TEXT,
                image_path=doc.image_path,   # page image, for the multimodal stage
                metadata=metadata,
            )
        )
    return chunks


def _image_chunk(doc: Document) -> Chunk:
    return Chunk(
        chunk_id=f"{doc.doc_id}::img",
        doc_id=doc.doc_id,
        text=doc.text,                # OCR'd labels, if any
        modality=Modality.IMAGE,
        image_path=doc.image_path,
        metadata=doc.metadata,
    )
