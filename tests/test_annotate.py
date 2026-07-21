"""Tests for the QA -> retrieval-label conversion."""

import json

import pytest

from rag_qa.data.annotate import (
    build_region_to_chunk,
    load_annotations,
    validate_annotations,
)
from rag_qa.schemas import Chunk


def _chunk(cid: str, region_ids: list[str]) -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id=cid.split("::")[0], text=f"text of {cid}",
        metadata={"region_ids": region_ids},
    )


CHUNKS = [_chunk("p1::c0", ["r1", "r2"]), _chunk("p2::c0", ["r3"])]
BY_ID = {c.chunk_id: c for c in CHUNKS}


def test_region_map_covers_every_region():
    mapping = build_region_to_chunk(CHUNKS)
    assert mapping == {"r1": "p1::c0", "r2": "p1::c0", "r3": "p2::c0"}


def test_region_map_is_empty_without_region_ids():
    assert build_region_to_chunk([Chunk(chunk_id="x", doc_id="x", text="t")]) == {}


def _write(tmp_path, rows):
    path = tmp_path / "labels.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


class TestValidate:
    def test_clean_file_has_no_issues(self, tmp_path):
        path = _write(tmp_path, [{"query": "q1", "positive_chunk_id": "p1::c0"}])
        assert validate_annotations(path, BY_ID) == []

    def test_dangling_positive_is_reported(self, tmp_path):
        # The failure that silently tanks every metric: a positive not in the index.
        path = _write(tmp_path, [{"query": "q", "positive_chunk_id": "nope::c0"}])
        issues = validate_annotations(path, BY_ID)
        assert len(issues) == 1 and "dangling" in issues[0]

    def test_empty_query_is_reported(self, tmp_path):
        path = _write(tmp_path, [{"query": "   ", "positive_chunk_id": "p1::c0"}])
        assert any("empty query" in i for i in validate_annotations(path, BY_ID))

    def test_duplicate_pair_is_reported(self, tmp_path):
        row = {"query": "q", "positive_chunk_id": "p1::c0"}
        path = _write(tmp_path, [row, dict(row)])
        assert any("duplicate" in i for i in validate_annotations(path, BY_ID))


class TestLoadAnnotations:
    def test_resolves_chunks(self, tmp_path):
        path = _write(tmp_path, [{"query": "q1", "positive_chunk_id": "p1::c0"}])
        examples = load_annotations(path, BY_ID)
        assert len(examples) == 1
        assert examples[0].positive.chunk_id == "p1::c0"
        assert examples[0].negatives == []

    def test_resolves_negatives(self, tmp_path):
        path = _write(tmp_path, [
            {"query": "q", "positive_chunk_id": "p1::c0", "negative_chunk_ids": ["p2::c0"]}
        ])
        assert load_annotations(path, BY_ID)[0].negatives[0].chunk_id == "p2::c0"

    def test_dangling_row_is_skipped_not_fatal(self, tmp_path):
        path = _write(tmp_path, [
            {"query": "bad", "positive_chunk_id": "gone::c0"},
            {"query": "good", "positive_chunk_id": "p1::c0"},
        ])
        examples = load_annotations(path, BY_ID)
        assert [e.query for e in examples] == ["good"]
