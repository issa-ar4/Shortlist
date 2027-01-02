"""Recommend the movies most training users liked.

It is the floor every model has to clear, and a surprisingly high one: on
MovieLens, the most popular movies are what a large share of users go on to
watch. It is also the fallback for anyone with no history.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl

from shortlist.data.load import POSITIVE_THRESHOLD


def seen_by_user(train: pl.DataFrame) -> dict[int, set[int]]:
    """Every movie each user rated in training, liked or not."""
    grouped = train.group_by("userId").agg(pl.col("movieId").unique())
    return {u: set(ms) for u, ms in grouped.iter_rows()}


class MostPopular:
    """Ranks movies by how many training users rated them 4 or more.

    Ties go to the lower movie ID so the list is the same on every run.
    Movies a user already rated in training are skipped for that user, since
    recommending something they've seen is a wasted slot.
    """

    def __init__(self, threshold: float = POSITIVE_THRESHOLD, exclude_seen: bool = True) -> None:
        self.threshold = threshold
        self.exclude_seen = exclude_seen
        self.ranking: list[int] = []
        self.counts: dict[int, int] = {}
        self.seen: dict[int, set[int]] = {}

    def fit(self, train: pl.DataFrame) -> MostPopular:
        counts = (
            train.filter(pl.col("rating") >= self.threshold)
            .group_by("movieId")
            .agg(pl.col("userId").n_unique().alias("n"))
            .sort(["n", "movieId"], descending=[True, False])
        )
        self.ranking = counts["movieId"].to_list()
        self.counts = dict(counts.iter_rows())
        self.seen = seen_by_user(train) if self.exclude_seen else {}
        return self

    def top(self, k: int, skip: set[int] | frozenset[int] = frozenset()) -> list[int]:
        """The ``k`` most popular movies not in ``skip``."""
        out = []
        for m in self.ranking:
            if len(out) == k:
                break
            if m not in skip:
                out.append(m)
        return out

    def recommend_from(self, ratings: pl.DataFrame, k: int) -> list[int]:
        """For someone known only by ``ratings`` (movieId, rating, ts): the
        most popular movies they haven't rated."""
        return self.top(k, set(ratings["movieId"].to_list()))

    def recommend(self, user_ids: Sequence[int], k: int) -> Mapping[int, list[int]]:
        empty: set[int] = set()
        return {u: self.top(k, self.seen.get(u, empty)) for u in user_ids}
