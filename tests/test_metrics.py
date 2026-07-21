"""Metric unit tests.

These pin the definitions of the numbers reported as the milestone-1 baseline, so a
later refactor can't silently change what "Recall@10" means.
"""

import math

import pytest

from rag_qa.eval import metrics

RANKED = ["a", "b", "c", "d", "e"]


class TestRecallAtK:
    def test_hit_at_rank_one(self):
        assert metrics.recall_at_k(RANKED, {"a"}, k=1) == 1.0

    def test_miss_outside_k(self):
        assert metrics.recall_at_k(RANKED, {"d"}, k=2) == 0.0

    def test_hit_inside_k(self):
        assert metrics.recall_at_k(RANKED, {"d"}, k=5) == 1.0

    def test_partial_recall_multiple_relevant(self):
        # "a" is in top-2, "e" is not -> 1 of 2 relevant found
        assert metrics.recall_at_k(RANKED, {"a", "e"}, k=2) == pytest.approx(0.5)

    def test_empty_relevant_set_is_zero_not_crash(self):
        assert metrics.recall_at_k(RANKED, set(), k=5) == 0.0


class TestMRR:
    def test_first_position(self):
        assert metrics.mrr(RANKED, {"a"}) == pytest.approx(1.0)

    def test_second_position(self):
        assert metrics.mrr(RANKED, {"b"}) == pytest.approx(0.5)

    def test_uses_first_relevant_only(self):
        # "b" (rank 2) comes before "d" (rank 4); MRR keys off the first hit
        assert metrics.mrr(RANKED, {"b", "d"}) == pytest.approx(0.5)

    def test_no_hit_is_zero(self):
        assert metrics.mrr(RANKED, {"zzz"}) == 0.0


class TestNDCG:
    def test_perfect_ranking_is_one(self):
        assert metrics.ndcg_at_k(RANKED, {"a"}, k=5) == pytest.approx(1.0)

    def test_second_position_discounted(self):
        # DCG = 1/log2(3), IDCG = 1/log2(2) = 1
        assert metrics.ndcg_at_k(RANKED, {"b"}, k=5) == pytest.approx(1 / math.log2(3))

    def test_miss_outside_k_is_zero(self):
        assert metrics.ndcg_at_k(RANKED, {"e"}, k=2) == 0.0

    def test_bounded_zero_to_one(self):
        for rel in ({"a"}, {"c"}, {"a", "e"}, {"b", "c", "d"}):
            score = metrics.ndcg_at_k(RANKED, rel, k=5)
            assert 0.0 <= score <= 1.0


class TestAveragePrecision:
    def test_single_relevant_first(self):
        assert metrics.average_precision(RANKED, {"a"}) == pytest.approx(1.0)

    def test_single_relevant_second(self):
        assert metrics.average_precision(RANKED, {"b"}) == pytest.approx(0.5)

    def test_two_relevant_consecutive(self):
        # hits at ranks 1 and 2 -> (1/1 + 2/2) / 2 = 1.0
        assert metrics.average_precision(RANKED, {"a", "b"}) == pytest.approx(1.0)

    def test_unretrieved_relevant_penalizes(self):
        # "a" hit at rank 1, "zzz" never retrieved -> (1/1) / 2 = 0.5
        assert metrics.average_precision(RANKED, {"a", "zzz"}) == pytest.approx(0.5)
