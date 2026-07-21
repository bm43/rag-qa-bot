"""Tests for the evaluation aggregator and the InfoNCE loss."""

import pytest
import torch

from rag_qa.eval.evaluate import aggregate
from rag_qa.training.losses import info_nce


class TestAggregate:
    def test_perfect_retrieval_scores_one(self):
        report = aggregate([["a", "b"], ["c", "d"]], [{"a"}, {"c"}], ks=(1,))
        assert report["recall@1"] == 1.0
        assert report["mrr"] == 1.0
        assert report["num_queries"] == 2

    def test_total_miss_scores_zero(self):
        report = aggregate([["x"], ["y"]], [{"a"}, {"c"}], ks=(1,))
        assert report["recall@1"] == 0.0 and report["mrr"] == 0.0

    def test_averages_across_queries(self):
        # one hit at rank 1, one miss -> recall@1 = 0.5, mrr = 0.5
        report = aggregate([["a", "z"], ["z", "z"]], [{"a"}, {"c"}], ks=(1,))
        assert report["recall@1"] == pytest.approx(0.5)
        assert report["mrr"] == pytest.approx(0.5)

    def test_recall_is_monotonic_in_k(self):
        ranked = [["z", "z", "a"]]
        report = aggregate(ranked, [{"a"}], ks=(1, 5))
        assert report["recall@1"] == 0.0 and report["recall@5"] == 1.0

    def test_empty_input_returns_empty(self):
        assert aggregate([], []) == {}


class TestInfoNCE:
    def test_perfect_alignment_gives_near_zero_loss(self):
        emb = torch.eye(4)
        loss = info_nce(emb, emb, temperature=0.05)
        assert loss.item() < 0.01

    def test_misaligned_pairs_give_higher_loss(self):
        emb = torch.eye(4)
        good = info_nce(emb, emb, temperature=0.05)
        bad = info_nce(emb, emb.roll(1, 0), temperature=0.05)
        assert bad.item() > good.item()

    def test_hard_negatives_increase_loss(self):
        q = torch.eye(4)
        # each negative is a near-copy of the query -> maximally confusing
        neg = q.unsqueeze(1).repeat(1, 2, 1) * 0.99
        assert info_nce(q, q, neg, 0.05).item() > info_nce(q, q, None, 0.05).item()

    def test_gradients_flow(self):
        q = torch.randn(4, 8, requires_grad=True)
        p = torch.randn(4, 8)
        info_nce(torch.nn.functional.normalize(q), torch.nn.functional.normalize(p)).backward()
        assert q.grad is not None and torch.isfinite(q.grad).all()
