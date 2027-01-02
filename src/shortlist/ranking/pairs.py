"""Labelled (user, candidate) pairs for one period, and the end-to-end metric.

The rankers train on one period and are judged on a later one. For each, the
two-tower model fitted on everything before the period retrieves candidates
for every user who likes something during it; the features are computed as
of the period's start, and a pair is labelled 1 if the user liked the movie
during the period. Validation pairs (retrieval fitted on train) train the
rankers; test pairs (retrieval refitted on train and validation) judge them.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from shortlist.data.load import POSITIVE_THRESHOLD
from shortlist.ranking.features import (
    attach_labels,
    candidate_recall,
    ranking_features,
    retrieve_candidates,
)


def labelled_pairs(
    recommender, history: pl.DataFrame, period: pl.DataFrame, candidates: int
) -> tuple[pl.DataFrame, float]:
    """Pairs for every user with a like in ``period``, from a recommender
    fitted on ``history``, and the candidate recall they allow."""
    users = sorted(set(period.filter(pl.col("rating") >= POSITIVE_THRESHOLD)["userId"].to_list()))
    cands = retrieve_candidates(recommender, users, candidates)
    cutoff = history["ts"].max() + timedelta(microseconds=1)
    pairs = attach_labels(ranking_features(cands, recommender.tables, history, cutoff), period)
    return pairs, candidate_recall(cands, period)


def recall_at_k(
    pairs: pl.DataFrame, score: str | pl.Expr, period: pl.DataFrame, k: int = 10
) -> float:
    """What the user would see: the share of each user's likes in ``period``
    that are in the top ``k`` of their candidates as ordered by ``score``,
    averaged over every user with a like in the period. Likes retrieval
    missed count as misses, so this measures retrieval and ranking together,
    where NDCG over the candidates measures the ranker alone."""
    expr = pl.col(score) if isinstance(score, str) else score
    liked = (
        period.filter(pl.col("rating") >= POSITIVE_THRESHOLD)
        .group_by("userId")
        .agg(pl.col("movieId").n_unique().alias("likes"))
    )
    if liked.is_empty():
        return float("nan")
    top = (
        pairs.select("userId", "movieId", "label", expr.cast(pl.Float64).alias("_s"))
        .sort(["userId", "_s", "movieId"], descending=[False, True, False], nulls_last=True)
        .with_columns(_rank=pl.int_range(pl.len()).over("userId"))
        .filter(pl.col("_rank") < k)
        .group_by("userId")
        .agg(pl.col("label").sum().alias("hits"))
    )
    per_user = liked.join(top, on="userId", how="left").with_columns(pl.col("hits").fill_null(0))
    return float((per_user["hits"] / per_user["likes"]).mean())
