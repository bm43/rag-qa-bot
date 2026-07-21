"""Round-trip tests for JSONL persistence and PM209-aware chunking."""

import pytest

from rag_qa.data import store
from rag_qa.data.chunking import chunk_pm209_document
from rag_qa.schemas import Chunk, Document, Modality


def _pm209_doc(units, doc_id="p1") -> Document:
    return Document(
        doc_id=doc_id,
        source_path="images/p1.jpg",
        modality=Modality.TEXT,
        text="\n".join(u["text"] for u in units),
        image_path="images/p1.jpg",
        metadata={
            "dataset": "pm209", "manual_id": "m1", "page_no": 1, "split": "train",
            "units": units,
            "regions": [{"id": r, "structure": "Text", "text": u["text"], "in_table": False}
                        for u in units for r in u["region_ids"]],
        },
    )


class TestStoreRoundTrip:
    def test_documents_survive_write_read(self, tmp_path):
        docs = [_pm209_doc([{"text": "hello world", "region_ids": ["r1"]}])]
        store.write_documents(docs, tmp_path)
        loaded = store.read_documents(tmp_path)
        assert len(loaded) == 1
        assert loaded[0].doc_id == "p1"
        assert loaded[0].text == "hello world"
        assert loaded[0].modality == Modality.TEXT
        assert loaded[0].metadata["units"] == docs[0].metadata["units"]

    def test_chunks_survive_write_read(self, tmp_path):
        chunks = [Chunk(chunk_id="p1::c0", doc_id="p1", text="body",
                        image_path="x.jpg", metadata={"region_ids": ["r1", "r2"]})]
        store.write_chunks(chunks, tmp_path)
        loaded = store.read_chunks(tmp_path)
        assert loaded[0].chunk_id == "p1::c0"
        assert loaded[0].metadata["region_ids"] == ["r1", "r2"]
        assert loaded[0].image_path == "x.jpg"

    def test_unicode_is_preserved(self, tmp_path):
        docs = [_pm209_doc([{"text": "café — 温度 5°C", "region_ids": ["r1"]}])]
        store.write_documents(docs, tmp_path)
        assert store.read_documents(tmp_path)[0].text == "café — 温度 5°C"

    def test_empty_collection_roundtrips(self, tmp_path):
        store.write_chunks([], tmp_path)
        assert store.read_chunks(tmp_path) == []


class TestPM209Chunking:
    def test_small_page_is_one_chunk(self):
        doc = _pm209_doc([
            {"text": "first line", "region_ids": ["r1"]},
            {"text": "second line", "region_ids": ["r2"]},
        ])
        chunks = chunk_pm209_document(doc, max_words=800)
        assert len(chunks) == 1
        assert chunks[0].chunk_id == "p1::c0"
        assert chunks[0].metadata["region_ids"] == ["r1", "r2"]
        assert chunks[0].metadata["num_chunks"] == 1

    def test_oversized_page_splits_between_units(self):
        units = [{"text": " ".join(["word"] * 30), "region_ids": [f"r{i}"]} for i in range(10)]
        chunks = chunk_pm209_document(_pm209_doc(units), max_words=100)
        assert len(chunks) > 1
        # Every region lands in exactly one chunk - no loss, no duplication.
        assigned = [r for c in chunks for r in c.metadata["region_ids"]]
        assert sorted(assigned) == sorted(f"r{i}" for i in range(10))
        assert len(assigned) == len(set(assigned))

    def test_table_unit_is_never_split(self):
        # A table block is one unit; even oversized it must stay intact.
        table = {"text": "\n".join(f"a{i} | b{i} | c{i}" for i in range(40)),
                 "region_ids": [f"t{i}" for i in range(120)]}
        chunks = chunk_pm209_document(_pm209_doc([table]), max_words=50)
        holding = [c for c in chunks if "a0 | b0 | c0" in c.text]
        assert len(holding) == 1
        assert "a39 | b39 | c39" in holding[0].text, "table row group was split"

    def test_chunk_metadata_excludes_bulky_fields(self):
        chunks = chunk_pm209_document(_pm209_doc([{"text": "x", "region_ids": ["r1"]}]))
        assert "units" not in chunks[0].metadata
        assert "regions" not in chunks[0].metadata
        assert chunks[0].metadata["manual_id"] == "m1"

    def test_non_pm209_doc_falls_back_to_generic(self):
        doc = Document(doc_id="d", source_path="d.txt", modality=Modality.TEXT,
                       text="Plain text. No units here.")
        chunks = chunk_pm209_document(doc, max_words=100)
        assert len(chunks) == 1 and chunks[0].text
