"""Ranking metrics for one user's recommendation list, plus catalogue-wide ones.

Relevance is binary: an item is relevant if the user rated it positively in
the evaluation window. ``recs`` is a ranked list of item IDs, best first.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence


def check_recs(recs: Sequence[int]) -> None:
    """Reject a list that repeats an item. A repeat could be counted as two hits."""
    if len(set(recs)) != len(recs):
        raise ValueError("recommendation list contains duplicates")


def recall_at_k(recs: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Share of the relevant items that appear in the top ``k``.

    The denominator is every relevant item, not ``min(k, |relevant|)``, so a
    user with 30 positives can score at most 10/30 at K=10. That matches how
    retrieval is judged later (how much of what the user wanted survives into
    the candidate set).
    """
    _check(recs, relevant, k)
    hits = sum(1 for item in recs[:k] if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recs: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Normalized discounted cumulative gain with binary relevance.

    A hit at rank ``r`` (1-based) is worth ``1 / log2(r + 1)``. The total is
    divided by the best possible total, which puts every relevant item first,
    so a perfect list scores 1 whatever the number of relevant items.
    """
    _check(recs, relevant, k)
    dcg = sum(1.0 / math.log2(rank + 2) for rank, item in enumerate(recs[:k]) if item in relevant)
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return dcg / ideal


def reciprocal_rank(recs: Sequence[int], relevant: Collection[int], k: int) -> float:
    """``1 / rank`` of the first relevant item in the top ``k``, or 0 if none.

    Averaged over users this is MRR: how far down a user has to look before
    the first thing they want.
    """
    _check(recs, relevant, k)
    for rank, item in enumerate(recs[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def coverage(rec_lists: Iterable[Sequence[int]], catalogue_size: int, k: int) -> float:
    """Share of the catalogue that shows up in at least one user's top ``k``.

    A model that shows everyone the same blockbusters can still score well on
    recall; low coverage is how that shows up.
    """
    if catalogue_size <= 0:
        raise ValueError("catalogue_size must be positive")
    shown: set[int] = set()
    for recs in rec_lists:
        shown.update(recs[:k])
    return len(shown) / catalogue_size


def average_popularity(
    rec_lists: Iterable[Sequence[int]], popularity: Mapping[int, float], k: int
) -> float:
    """Average recommendation popularity (ARP).

    The mean, over users, of the mean popularity of the items in their top
    ``k``. An item missing from ``popularity`` never appeared in training and
    counts as 0. Users with an empty list are skipped.
    """
    per_user = [
        sum(popularity.get(item, 0.0) for item in recs[:k]) / len(recs[:k])
        for recs in rec_lists
        if recs
    ]
    return sum(per_user) / len(per_user) if per_user else 0.0


def long_tail_share(rec_lists: Iterable[Sequence[int]], head: Collection[int], k: int) -> float:
    """Share of all recommended slots filled by items outside the popular ``head``."""
    total = tail = 0
    for recs in rec_lists:
        for item in recs[:k]:
            total += 1
            tail += item not in head
    return tail / total if total else 0.0


def popular_head(popularity: Mapping[int, float], share: float = 0.2) -> set[int]:
    """The most popular ``share`` of items, by training popularity.

    Ties at the boundary are broken by item ID so the head is the same on
    every run.
    """
    if not 0.0 < share <= 1.0:
        raise ValueError(f"share must be in (0, 1], got {share}")
    ranked = sorted(popularity, key=lambda item: (-popularity[item], item))
    return set(ranked[: math.ceil(len(ranked) * share)])


def _check(recs: Sequence[int], relevant: Collection[int], k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not relevant:
        raise ValueError("no relevant items: users without positives must be skipped")
    check_recs(recs)
