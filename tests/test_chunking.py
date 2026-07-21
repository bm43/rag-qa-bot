"""Chunking unit tests."""

import pytest

from rag_qa.data import chunking
from rag_qa.schemas import Document, Modality


def _text_doc(text: str) -> Document:
    return Document(
        doc_id="d1", source_path="x.txt", modality=Modality.TEXT,
        text=text, metadata={"brand": "acme"},
    )


class TestTextChunking:
    def test_short_text_is_one_chunk(self):
        chunks = chunking.chunk_document(_text_doc("Short manual text."), chunk_size=100)
        assert len(chunks) == 1
        assert chunks[0].chunk_id == "d1::c0"

    def test_long_text_splits_into_several(self):
        doc = _text_doc(" ".join(f"Sentence number {i} here." for i in range(200)))
        chunks = chunking.chunk_document(doc, chunk_size=50, overlap=10)
        assert len(chunks) > 1
        assert all(c.doc_id == "d1" for c in chunks)
        assert [c.chunk_id for c in chunks] == [f"d1::c{i}" for i in range(len(chunks))]

    def test_chunks_respect_size_budget(self):
        doc = _text_doc(" ".join(f"Word {i} filler text here." for i in range(200)))
        chunks = chunking.chunk_document(doc, chunk_size=50, overlap=10)
        # Whole-sentence packing may overshoot slightly, but never wildly.
        assert all(len(c.text.split()) <= 50 for c in chunks)

    def test_no_chunk_ends_mid_sentence(self):
        doc = _text_doc(" ".join(f"Sentence {i} ends properly." for i in range(60)))
        chunks = chunking.chunk_document(doc, chunk_size=40, overlap=8)
        assert all(c.text.rstrip().endswith((".", "!", "?")) for c in chunks)

    def test_overlap_shares_content_between_neighbors(self):
        doc = _text_doc(" ".join(f"Sentence {i} here now." for i in range(60)))
        chunks = chunking.chunk_document(doc, chunk_size=40, overlap=12)
        first, second = set(chunks[0].text.split()), set(chunks[1].text.split())
        assert first & second, "consecutive chunks should share overlap words"

    def test_metadata_propagates(self):
        chunks = chunking.chunk_document(_text_doc("Some text."), chunk_size=100)
        assert chunks[0].metadata["brand"] == "acme"

    def test_empty_text_yields_no_chunks(self):
        assert chunking.chunk_document(_text_doc("   "), chunk_size=100) == []

    def test_sentence_longer_than_chunk_is_hard_split(self):
        doc = _text_doc(" ".join(["word"] * 300) + ".")
        chunks = chunking.chunk_document(doc, chunk_size=50, overlap=10)
        assert len(chunks) > 1
        assert all(len(c.text.split()) <= 50 for c in chunks)

    def test_overlap_not_smaller_than_chunk_size_raises(self):
        # Guards the non-advancing-loop footgun.
        with pytest.raises(ValueError, match="must be smaller"):
            chunking.chunk_document(_text_doc("a. b. c."), chunk_size=10, overlap=10)


class TestImageChunking:
    def test_image_document_single_chunk(self):
        doc = Document(
            doc_id="s1", source_path="x.png", modality=Modality.IMAGE,
            text="OCR labels", image_path="x.png",
        )
        chunks = chunking.chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].modality == Modality.IMAGE
        assert chunks[0].image_path == "x.png"


def test_max_safe_chunk_size_converts_tokens_to_words():
    # A token budget always maps to a smaller word budget (>1 token per word).
    assert chunking.max_safe_chunk_size(512) < 512
    # BGE-M3's real 8192-token window is far above the size we actually chunk to,
    # confirming the encoder is not the binding constraint.
    assert chunking.max_safe_chunk_size(8192) > 1000
