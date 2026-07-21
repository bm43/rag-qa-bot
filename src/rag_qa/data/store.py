from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from rag_qa.schemas import Chunk, Document, Modality

DOCUMENTS_FILENAME = "documents.jsonl"
CHUNKS_FILENAME = "chunks.jsonl"


def document_to_dict(doc: Document) -> dict:
    return {
        "doc_id": doc.doc_id,
        "source_path": doc.source_path,
        "modality": doc.modality.value,
        "text": doc.text,
        "image_path": doc.image_path,
        "metadata": doc.metadata,
    }


def document_from_dict(raw: dict) -> Document:
    return Document(
        doc_id=raw["doc_id"],
        source_path=raw["source_path"],
        modality=Modality(raw["modality"]),
        text=raw["text"],
        image_path=raw.get("image_path"),
        metadata=raw.get("metadata") or {},
    )


def chunk_to_dict(chunk: Chunk) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "text": chunk.text,
        "modality": chunk.modality.value,
        "image_path": chunk.image_path,
        "metadata": chunk.metadata,
    }


def chunk_from_dict(raw: dict) -> Chunk:
    return Chunk(
        chunk_id=raw["chunk_id"],
        doc_id=raw["doc_id"],
        text=raw["text"],
        modality=Modality(raw.get("modality", "text")),
        image_path=raw.get("image_path"),
        metadata=raw.get("metadata") or {},
    )


def _write_jsonl(path: Path, rows: Iterator[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_documents(documents: list[Document], out_dir: str | Path) -> Path:
    path = Path(out_dir) / DOCUMENTS_FILENAME
    _write_jsonl(path, (document_to_dict(d) for d in documents))
    return path


def read_documents(out_dir: str | Path) -> list[Document]:
    return [document_from_dict(r) for r in _read_jsonl(Path(out_dir) / DOCUMENTS_FILENAME)]


def write_chunks(chunks: list[Chunk], out_dir: str | Path) -> Path:
    path = Path(out_dir) / CHUNKS_FILENAME
    _write_jsonl(path, (chunk_to_dict(c) for c in chunks))
    return path


def read_chunks(out_dir: str | Path) -> list[Chunk]:
    return [chunk_from_dict(r) for r in _read_jsonl(Path(out_dir) / CHUNKS_FILENAME)]
