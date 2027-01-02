"""Scoring recommendations for new users, known only by their first few ratings.

The cold-start users were set aside before any model saw the data (see
``data/splits.py``), so no model has trained on them. Each one is replayed as
if they had just signed up: a model is handed their first ``n`` ratings, in
the order they made them, and asked for a top-k list. It is judged on the
movies they went on to like.

Two choices keep the comparison fair:

- The later likes are the same at every ``n``. They are the likes after the
  first ``max(givens)`` ratings, so a user with 3 ratings given and one with
  10 given are judged on the same movies, and a rise in recall with ``n``
  comes from the extra ratings, not from an easier target. Users with no
  like after that point are left out.
- Only ratings made before the models' training cutoff are used. A model
  fitted on train can't know a movie released later, and a user's later
  likes of those movies would count against every model equally.

A model is anything with ``recommend_from(ratings, k)``, where ``ratings``
has the columns movieId, rating and ts. It should skip movies in ``ratings``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import polars as pl

from shortlist.data.load import POSITIVE_THRESHOLD
from shortlist.eval import metrics


class ColdStartRecommender(Protocol):
    def recommend_from(self, ratings: pl.DataFrame, k: int) -> Sequence[int]:
        """Up to ``k`` movie IDs for someone known only by ``ratings``."""
        ...


@dataclass(frozen=True)
class ColdUser:
    user: int
    ratings: pl.DataFrame  # movieId, rating, ts in time order; the first max(givens) are given
    later_likes: frozenset[int]


@dataclass(frozen=True)
class ColdStartRow:
    model: str
    given: int
    users: int
    recall: Mapping[int, float]
    ndcg: Mapping[int, float]


def cold_users(
    cold_start: pl.DataFrame,
    givens: Sequence[int],
    before: datetime | None = None,
    threshold: float = POSITIVE_THRESHOLD,
) -> list[ColdUser]:
    """Every cold-start user with at least one like after their first
    ``max(givens)`` ratings, counting only ratings made before ``before``."""
    if not givens or min(givens) <= 0:
        raise ValueError(f"givens must be positive, got {givens}")
    most = max(givens)
    ratings = cold_start if before is None else cold_start.filter(pl.col("ts") < before)
    out = []
    for (user,), r in ratings.sort("userId", "ts", "movieId").group_by(
        "userId", maintain_order=True
    ):
        r = r.select("movieId", "rating", "ts")
        given = set(r["movieId"].head(most).to_list())
        later = r.slice(most).filter(pl.col("rating") >= threshold)["movieId"].to_list()
        likes = frozenset(m for m in later if m not in given)
        if r.height > most and likes:
            out.append(ColdUser(int(user), r, likes))
    return out


def evaluate_cold_start(
    models: Mapping[str, ColdStartRecommender],
    users: Sequence[ColdUser],
    givens: Sequence[int],
    ks: Sequence[int] = (10, 100),
    log: Callable[[str], None] = lambda _: None,
) -> list[ColdStartRow]:
    """Recall and NDCG at every ``k`` for every model at every number of
    given ratings, averaged over ``users``."""
    if not users:
        raise ValueError("no cold-start users to score")
    ks = tuple(sorted(set(ks)))
    rows = []
    for name, model in models.items():
        for n in sorted(set(givens)):
            log(f"{name}, {n} ratings given")
            recall = {k: 0.0 for k in ks}
            ndcg = {k: 0.0 for k in ks}
            for u in users:
                recs = list(model.recommend_from(u.ratings.head(n), ks[-1]))
                metrics.check_recs(recs)
                for k in ks:
                    recall[k] += metrics.recall_at_k(recs, u.later_likes, k)
                    ndcg[k] += metrics.ndcg_at_k(recs, u.later_likes, k)
            count = len(users)
            rows.append(
                ColdStartRow(
                    name,
                    n,
                    count,
                    {k: v / count for k, v in recall.items()},
                    {k: v / count for k, v in ndcg.items()},
                )
            )
    return rows


def cold_start_table(rows: Sequence[ColdStartRow]) -> str:
    ks = sorted(rows[0].recall)
    head = ["model", "ratings given"] + [f"Recall@{k}" for k in ks] + [f"NDCG@{k}" for k in ks]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r.model, str(r.given)]
        cells += [f"{r.recall[k]:.4f}" for k in ks] + [f"{r.ndcg[k]:.4f}" for k in ks]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
