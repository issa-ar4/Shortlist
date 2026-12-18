import math

import pytest

from shortlist.eval import metrics as m

RECS = [5, 1, 7, 3, 9]
RELEVANT = {1, 3, 8}  # hits at ranks 2 and 4; item 8 never recommended


def test_recall_hand_computed():
    assert m.recall_at_k(RECS, RELEVANT, 5) == pytest.approx(2 / 3)
    assert m.recall_at_k(RECS, RELEVANT, 2) == pytest.approx(1 / 3)
    assert m.recall_at_k(RECS, RELEVANT, 1) == 0.0
    # K past the end of the list just uses the whole list.
    assert m.recall_at_k(RECS, RELEVANT, 100) == pytest.approx(2 / 3)


def test_ndcg_hand_computed():
    # DCG@5 = 1/log2(3) + 1/log2(5); ideal puts all 3 relevant items first.
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert m.ndcg_at_k(RECS, RELEVANT, 5) == pytest.approx(dcg / ideal)
    assert m.ndcg_at_k(RECS, RELEVANT, 5) == pytest.approx(0.49819, abs=1e-5)
    # At K=2 the ideal only has room for two hits.
    assert m.ndcg_at_k(RECS, RELEVANT, 2) == pytest.approx(
        (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    )
    assert m.ndcg_at_k(RECS, RELEVANT, 1) == 0.0


def test_ndcg_perfect_and_reversed():
    assert m.ndcg_at_k([1, 3, 8, 4], RELEVANT, 3) == pytest.approx(1.0)
    # Same hits lower down score less.
    assert m.ndcg_at_k([4, 5, 1, 3, 8], RELEVANT, 5) < m.ndcg_at_k([1, 3, 8, 4, 5], RELEVANT, 5)


def test_reciprocal_rank_hand_computed():
    assert m.reciprocal_rank(RECS, RELEVANT, 5) == 0.5
    assert m.reciprocal_rank([1, 2], RELEVANT, 5) == 1.0
    assert m.reciprocal_rank([4, 5, 6, 3], RELEVANT, 4) == 0.25
    assert m.reciprocal_rank([4, 5, 6, 3], RELEVANT, 3) == 0.0
    assert m.reciprocal_rank([], RELEVANT, 3) == 0.0


def test_coverage_hand_computed():
    lists = [[1, 2, 3], [3, 4, 5]]
    assert m.coverage(lists, catalogue_size=10, k=2) == pytest.approx(0.4)
    assert m.coverage(lists, catalogue_size=10, k=3) == pytest.approx(0.5)
    assert m.coverage([], catalogue_size=10, k=3) == 0.0


def test_average_popularity_hand_computed():
    pop = {1: 0.5, 2: 0.1, 3: 0.3, 4: 0.2}
    # User A: (0.5 + 0.1) / 2 = 0.3. User B: (0.3 + 0, unseen item) / 2 = 0.15.
    assert m.average_popularity([[1, 2], [3, 9]], pop, k=2) == pytest.approx(0.225)
    # Short lists average over what they have; empty lists are skipped.
    assert m.average_popularity([[1], []], pop, k=5) == pytest.approx(0.5)
    assert m.average_popularity([], pop, k=5) == 0.0


def test_popular_head_and_long_tail():
    pop = {i: 1 / i for i in range(1, 11)}  # item 1 most popular
    assert m.popular_head(pop, 0.2) == {1, 2}
    assert m.popular_head({7: 0.5, 3: 0.5, 9: 0.1}, 0.34) == {3, 7}  # ceil(1.02) = 2
    assert m.popular_head({7: 0.5, 3: 0.5, 9: 0.1}, 0.3) == {3}  # tie broken by ID
    # 5 slots, 3 of them (2, 4, 5) outside the head.
    assert m.long_tail_share([[1, 2], [3, 4, 5]], {1, 3}, k=3) == pytest.approx(3 / 5)
    assert m.long_tail_share([], {1}, k=3) == 0.0


@pytest.mark.parametrize("fn", [m.recall_at_k, m.ndcg_at_k, m.reciprocal_rank])
def test_rejects_bad_input(fn):
    with pytest.raises(ValueError, match="duplicates"):
        fn([1, 2, 1], {1}, 3)
    with pytest.raises(ValueError, match="relevant"):
        fn([1, 2], set(), 3)
    with pytest.raises(ValueError, match="k must"):
        fn([1, 2], {1}, 0)


def test_rejects_bad_settings():
    with pytest.raises(ValueError):
        m.coverage([[1]], catalogue_size=0, k=1)
    with pytest.raises(ValueError):
        m.popular_head({1: 1.0}, 0.0)
