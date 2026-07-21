"""VectorStore tests using synthetic vectors — no model download required."""

import numpy as np
import pytest

from rag_qa.index.vector_store import VectorStore, l2_normalize
from rag_qa.schemas import Chunk

DIM = 8


def _chunks(n: int) -> list[Chunk]:
    return [Chunk(chunk_id=f"c{i}", doc_id="d1", text=f"chunk {i}") for i in range(n)]


def _orthogonal_embeddings(n: int) -> np.ndarray:
    """One-hot rows: each vector is its own nearest neighbor, so ranking is predictable."""
    emb = np.zeros((n, DIM), dtype=np.float32)
    for i in range(n):
        emb[i, i % DIM] = 1.0
    return emb


class TestNormalize:
    def test_unit_norm(self):
        out = l2_normalize(np.array([[3.0, 4.0]], dtype=np.float32))
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0)

    def test_zero_row_does_not_produce_nan(self):
        out = l2_normalize(np.array([[0.0, 0.0]], dtype=np.float32))
        assert not np.isnan(out).any()


class TestAddAndSearch:
    def test_len_tracks_added_vectors(self):
        store = VectorStore(dim=DIM)
        store.add(_orthogonal_embeddings(5), _chunks(5))
        assert len(store) == 5

    def test_exact_match_ranks_first(self):
        store = VectorStore(dim=DIM)
        emb = _orthogonal_embeddings(DIM)
        store.add(emb, _chunks(DIM))
        results = store.search(emb[3], top_k=3)
        assert results[0][0].chunk_id == "c3"
        assert results[0][1] == pytest.approx(1.0, abs=1e-5)

    def test_scores_descend(self):
        store = VectorStore(dim=DIM)
        rng = np.random.default_rng(0)
        store.add(rng.normal(size=(20, DIM)).astype(np.float32), _chunks(20))
        scores = [s for _, s in store.search(rng.normal(size=DIM).astype(np.float32), top_k=10)]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_larger_than_corpus_is_clamped(self):
        store = VectorStore(dim=DIM)
        store.add(_orthogonal_embeddings(3), _chunks(3))
        assert len(store.search(_orthogonal_embeddings(3)[0], top_k=100)) == 3

    def test_search_empty_store_returns_empty(self):
        assert VectorStore(dim=DIM).search(np.ones(DIM, dtype=np.float32)) == []

    def test_mismatched_lengths_raise(self):
        store = VectorStore(dim=DIM)
        with pytest.raises(ValueError, match="must align"):
            store.add(_orthogonal_embeddings(5), _chunks(4))

    def test_wrong_dim_raises(self):
        store = VectorStore(dim=DIM)
        with pytest.raises(ValueError, match="expected dim"):
            store.add(np.zeros((2, DIM + 1), dtype=np.float32), _chunks(2))


class TestPersistence:
    def test_roundtrip_preserves_results(self, tmp_path):
        store = VectorStore(dim=DIM)
        emb = _orthogonal_embeddings(DIM)
        store.add(emb, _chunks(DIM))
        before = store.search(emb[2], top_k=3)

        store.save(tmp_path / "idx")
        reloaded = VectorStore.load(tmp_path / "idx")

        after = reloaded.search(emb[2], top_k=3)
        assert len(reloaded) == len(store)
        assert [c.chunk_id for c, _ in after] == [c.chunk_id for c, _ in before]
        assert after[0][0].text == "chunk 2"
