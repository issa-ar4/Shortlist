"""Score any recommender the same way on a split.

A model is anything with ``recommend(user_ids, k)`` returning a ranked list
per user. The harness builds the ground truth from the evaluation window,
asks the model for each user's top ``max(ks)``, and reports every metric at
every cutoff. Popularity comes from training data only, so the popularity-bias
numbers never use the period being evaluated.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import polars as pl

from shortlist.data.load import POSITIVE_THRESHOLD
from shortlist.eval import metrics


class Recommender(Protocol):
    def recommend(self, user_ids: Sequence[int], k: int) -> Mapping[int, Sequence[int]]:
        """Up to ``k`` movie IDs per user, best first."""
        ...


def ground_truth(
    ratings: pl.DataFrame, threshold: float = POSITIVE_THRESHOLD
) -> dict[int, set[int]]:
    """Each user's positively rated movies in ``ratings``. Users with none are left out."""
    pos = ratings.filter(pl.col("rating") >= threshold)
    grouped = pos.group_by("userId").agg(pl.col("movieId").unique())
    return {row["userId"]: set(row["movieId"]) for row in grouped.iter_rows(named=True)}


def item_popularity(train: pl.DataFrame, threshold: float = POSITIVE_THRESHOLD) -> dict[int, float]:
    """Share of training users who rated each movie positively."""
    users = train["userId"].n_unique()
    if users == 0:
        return {}
    pos = train.filter(pl.col("rating") >= threshold)
    counts = pos.group_by("movieId").agg(pl.col("userId").n_unique().alias("n"))
    return {row["movieId"]: row["n"] / users for row in counts.iter_rows(named=True)}


def users_with_likes(ratings: pl.DataFrame, threshold: float = POSITIVE_THRESHOLD) -> set[int]:
    """Users with at least one positive rating in ``ratings``."""
    return set(ratings.filter(pl.col("rating") >= threshold)["userId"].unique().to_list())


def history_groups(
    fit_on: pl.DataFrame, threshold: float = POSITIVE_THRESHOLD
) -> dict[str, Callable[[int], bool]]:
    """Split evaluated users by whether they liked anything in the data the model saw.

    "new" users have no likes before the cutoff (most never rated anything
    before it); "returning" users have at least one. The two groups ask very
    different things of a model, so their scores are worth seeing apart.
    """
    liked = users_with_likes(fit_on, threshold)
    return {"returning": liked.__contains__, "new": lambda u: u not in liked}


@dataclass
class Report:
    users: int
    ks: tuple[int, ...]
    # metric name -> {k: value}
    metrics: dict[str, dict[int, float]] = field(default_factory=dict)
    # group name -> the same metrics over only that group's users
    groups: dict[str, Report] = field(default_factory=dict)

    def get(self, name: str, k: int) -> float:
        return self.metrics[name][k]

    def as_dict(self) -> dict[str, float | int]:
        flat: dict[str, float | int] = {"users": self.users}
        for name, by_k in self.metrics.items():
            for k, value in by_k.items():
                flat[f"{name}@{k}"] = value
        return flat

    def table(self) -> str:
        """A plain-text table, one row per metric and one column per K."""
        names = list(self.metrics)
        width = max(len(n) for n in names)
        header = " " * width + "".join(f"{'@' + str(k):>10}" for k in self.ks)
        rows = [
            n.ljust(width) + "".join(f"{self.metrics[n][k]:>10.4f}" for k in self.ks) for n in names
        ]
        return "\n".join([f"{self.users} users", header, *rows])


def evaluate(
    model: Recommender,
    train: pl.DataFrame,
    eval_ratings: pl.DataFrame,
    catalogue: Sequence[int],
    ks: Sequence[int] = (10, 100),
    threshold: float = POSITIVE_THRESHOLD,
    groups: Mapping[str, Callable[[int], bool]] | None = None,
) -> Report:
    """Score ``model`` on the users who have positives in ``eval_ratings``.

    ``catalogue`` is every movie the model could recommend; coverage is
    measured against it. ``groups`` maps a name to a test for user ids; each
    group's users are also scored on their own, from the same recommendations,
    into ``Report.groups``.
    """
    ks = tuple(sorted(set(ks)))
    if not ks or ks[0] <= 0:
        raise ValueError(f"ks must be positive, got {ks}")
    truth = ground_truth(eval_ratings, threshold)
    if not truth:
        raise ValueError("no user has a positive rating in the evaluation set")
    users = sorted(truth)
    max_k = ks[-1]
    recs = model.recommend(users, max_k)

    lists: dict[int, list[int]] = {}
    for user in users:
        got = list(recs.get(user, []))
        if len(got) > max_k:
            raise ValueError(f"user {user} got {len(got)} recommendations, asked for {max_k}")
        metrics.check_recs(got)
        lists[user] = got

    popularity = item_popularity(train, threshold)
    head = metrics.popular_head(popularity) if popularity else set()
    report = _report(users, lists, truth, ks, catalogue, popularity, head)
    for name, member in (groups or {}).items():
        group = [u for u in users if member(u)]
        if group:
            report.groups[name] = _report(group, lists, truth, ks, catalogue, popularity, head)
    return report


def _report(
    users: Sequence[int],
    lists: Mapping[int, list[int]],
    truth: Mapping[int, set[int]],
    ks: tuple[int, ...],
    catalogue: Sequence[int],
    popularity: Mapping[int, float],
    head: Collection[int],
) -> Report:
    report = Report(users=len(users), ks=ks)
    for name in ("recall", "ndcg", "mrr", "coverage", "avg_popularity", "long_tail_share"):
        report.metrics[name] = {}
    n = len(users)
    lists = {u: lists[u] for u in users}
    for k in ks:
        report.metrics["recall"][k] = (
            sum(metrics.recall_at_k(lists[u], truth[u], k) for u in users) / n
        )
        report.metrics["ndcg"][k] = sum(metrics.ndcg_at_k(lists[u], truth[u], k) for u in users) / n
        report.metrics["mrr"][k] = (
            sum(metrics.reciprocal_rank(lists[u], truth[u], k) for u in users) / n
        )
        report.metrics["coverage"][k] = metrics.coverage(lists.values(), len(set(catalogue)), k)
        report.metrics["avg_popularity"][k] = metrics.average_popularity(
            lists.values(), popularity, k
        )
        report.metrics["long_tail_share"][k] = metrics.long_tail_share(lists.values(), head, k)
    return report
