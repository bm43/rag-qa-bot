"""Core data types shared across training and inference.

These are the vocabulary of the whole system: a raw source becomes a `Document`,
which is split into `Chunk`s, which are indexed and retrieved. Training consumes
`TrainingExample`s built from annotations over those chunks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Modality(str, Enum):
    TEXT = "text"          # device docs, technician reports
    IMAGE = "image"        # schematic diagrams


@dataclass
class Document:
    """A source file after ingestion, before chunking."""

    doc_id: str
    source_path: str
    modality: Modality
    text: str = ""                       # extracted text (OCR text for schematics)
    image_path: Optional[str] = None     # set when modality == IMAGE
    metadata: dict = field(default_factory=dict)  # device model, report date, etc.


@dataclass
class Chunk:
    """The unit that gets embedded, indexed, and retrieved."""

    chunk_id: str
    doc_id: str
    text: str
    modality: Modality = Modality.TEXT
    image_path: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class TrainingExample:
    """One annotated retrieval example.

    - Pairs:    query + positive        (in-batch negatives supply the rest)
    - Triplets: query + positive + hard negatives (explicitly mined)
    """

    query: str
    positive: Chunk
    negatives: list[Chunk] = field(default_factory=list)


@dataclass
class RetrievedChunk:
    """A chunk returned by retrieval, carrying its score and stage provenance."""

    chunk: Chunk
    score: float
    stage: str = "dense"   # "dense" | "sparse" | "reranked"


@dataclass
class Answer:
    """Final RAG output returned to the caller."""

    query: str
    text: str
    citations: list[RetrievedChunk] = field(default_factory=list)
