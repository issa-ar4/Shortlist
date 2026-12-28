"""Features for each (user, candidate) pair, for the ranking stage.

Retrieval hands the ranker a few hundred candidate movies per user. The ranker
sees much more about each pair than the two towers could: how retrieval
scored it, the movie's own statistics, how the user rates, how much the
user's liked movies share the candidate's genres, overall and lately, and how
long ago the user was last active. Every feature comes from data before the
cutoff, the moment the candidates are scored for, so training a ranker on
one period and scoring another can't leak the answers.

The columns, all floats, are listed in :data:`FEATURES`. A missing value is
NaN, never a made-up number: a movie with no release year has no age, and a
user with no ratings has no mean rating. LightGBM handles NaN itself, and a
network imputes it (filling the value and adding a "was missing" column).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

import polars as pl

from shortlist.data.features import FeatureTables
from shortlist.data.load import POSITIVE_THRESHOLD

RECENT_LIKES = 10  # likes that count as the user's recent taste

FEATURES = (
    # How retrieval saw the pair.
    "retrieval_score",
    "retrieval_rank",
    # The movie, from training-period ratings and the catalogue.
    "item_log_ratings",
    "item_log_likes",
    "item_mean_rating",
    "item_popularity",
    "item_age_years",
    "item_genres",
    # The user.
    "user_log_ratings",
    "user_log_likes",
    "user_mean_rating",
    "user_days_since_rating",
    "user_days_since_like",
    # The pair: how much of the user's taste the candidate's genres cover.
    "genre_affinity_mean",
    "genre_affinity_max",
    "recent_genre_affinity_mean",
    "recent_genre_affinity_max",
    "rating_gap",  # the movie's mean rating minus the user's
)


def retrieve_candidates(recommender, user_ids: Sequence[int], k: int) -> pl.DataFrame:
    """The top ``k`` unseen movies per user from a retrieval model, with scores.

    ``recommender`` needs ``recommend_scored(user_ids, k)``, returning each
    user's ``[(movieId, score), ...]`` best first. Ranks start at 1.
    """
    rows = {"userId": [], "movieId": [], "retrieval_score": [], "retrieval_rank": []}
    for user, scored in recommender.recommend_scored(list(user_ids), k).items():
        for rank, (movie, score) in enumerate(scored, start=1):
            rows["userId"].append(user)
            rows["movieId"].append(movie)
            rows["retrieval_score"].append(float(score))
            rows["retrieval_rank"].append(float(rank))
    return pl.DataFrame(
        rows,
        schema={
            "userId": pl.Int64,
            "movieId": pl.Int64,
            "retrieval_score": pl.Float64,
            "retrieval_rank": pl.Float64,
        },
    ).sort("userId", "retrieval_rank")


def genre_profiles(
    ratings: pl.DataFrame,
    items: pl.DataFrame,
    cutoff: datetime,
    recent: int = RECENT_LIKES,
    threshold: float = POSITIVE_THRESHOLD,
) -> pl.DataFrame:
    """Each user's share of liked movies in each genre: over every like before
    ``cutoff`` (``share``) and over the last ``recent`` of them (``recent_share``).

    A movie with three genres counts once for each, so a user's shares can add
    up to more than 1. A share is the fraction of the user's liked movies that
    carry the genre, which is what the affinity features average.
    """
    likes = (
        ratings.filter((pl.col("ts") < cutoff) & (pl.col("rating") >= threshold))
        .select("userId", "movieId", "ts")
        .sort("userId", "ts", "movieId")
        .with_columns(
            # Rows are sorted by time within each user. Lengths are unsigned,
            # so the subtraction is done in signed integers.
            (
                pl.int_range(pl.len()).over("userId").cast(pl.Int64)
                >= pl.len().over("userId").cast(pl.Int64) - recent
            ).alias("recent")
        )
        .with_columns(
            pl.len().over("userId").alias("n"),
            pl.col("recent").sum().over("userId").alias("n_recent"),
        )
        .join(items.select("movieId", "genres"), on="movieId", how="left")
        .explode("genres")
        .rename({"genres": "genre"})
        .drop_nulls("genre")
    )
    return (
        likes.group_by("userId", "genre")
        .agg(
            (pl.len() / pl.col("n").first()).alias("share"),
            (pl.col("recent").sum() / pl.col("n_recent").first()).alias("recent_share"),
        )
        .sort("userId", "genre")
    )


def _days(cutoff: datetime, col: str) -> pl.Expr:
    return ((pl.lit(cutoff) - pl.col(col)).dt.total_seconds() / 86400.0).cast(pl.Float64)


def ranking_features(
    candidates: pl.DataFrame,
    tables: FeatureTables,
    ratings: pl.DataFrame,
    cutoff: datetime,
    recent: int = RECENT_LIKES,
    threshold: float = POSITIVE_THRESHOLD,
) -> pl.DataFrame:
    """One row per candidate pair: ``userId``, ``movieId`` and every column of
    :data:`FEATURES`, in the candidates' order.

    ``tables`` must be built with the same ``cutoff`` (the two-tower model
    keeps the ones it was fitted with), and only ``ratings`` before the
    cutoff are read, whatever else the frame holds.
    """
    items = tables.items.select(
        "movieId",
        (pl.col("n_ratings").cast(pl.Float64).log1p()).alias("item_log_ratings"),
        (pl.col("n_positives").cast(pl.Float64).log1p()).alias("item_log_likes"),
        pl.col("mean_rating").cast(pl.Float64).alias("item_mean_rating"),
        pl.col("popularity").cast(pl.Float64).alias("item_popularity"),
        (pl.lit(float(cutoff.year)) - pl.col("year").cast(pl.Float64)).alias("item_age_years"),
        pl.col("genres").list.len().cast(pl.Float64).alias("item_genres"),
    )
    users = (
        tables.users.select(
            "userId",
            (pl.col("n_ratings").cast(pl.Float64).log1p()).alias("user_log_ratings"),
            (pl.col("n_positives").cast(pl.Float64).log1p()).alias("user_log_likes"),
            pl.col("mean_rating").cast(pl.Float64).alias("user_mean_rating"),
            _days(cutoff, "last_ts").alias("user_days_since_rating"),
            pl.col("history_ts").list.max().alias("last_like"),
        )
        .with_columns(_days(cutoff, "last_like").alias("user_days_since_like"))
        .drop("last_like")
    )

    profile = genre_profiles(ratings, tables.items, cutoff, recent, threshold)
    pairs = candidates.select("userId", "movieId").unique()
    affinity = (
        pairs.join(tables.items.select("movieId", "genres"), on="movieId", how="left")
        .explode("genres")
        .rename({"genres": "genre"})
        .join(profile, on=["userId", "genre"], how="left")
        .with_columns(pl.col("share").fill_null(0.0), pl.col("recent_share").fill_null(0.0))
        .group_by("userId", "movieId")
        .agg(
            pl.col("share").mean().alias("genre_affinity_mean"),
            pl.col("share").max().alias("genre_affinity_max"),
            pl.col("recent_share").mean().alias("recent_genre_affinity_mean"),
            pl.col("recent_share").max().alias("recent_genre_affinity_max"),
        )
    )
    out = (
        candidates.with_row_index("_order")
        .join(items, on="movieId", how="left")
        .join(users, on="userId", how="left")
        .join(affinity, on=["userId", "movieId"], how="left")
        .with_columns(
            (pl.col("item_mean_rating") - pl.col("user_mean_rating")).alias("rating_gap"),
            # A user absent from the tables has rated nothing before the cutoff.
            pl.col("user_log_ratings").fill_null(0.0),
            pl.col("user_log_likes").fill_null(0.0),
        )
        .sort("_order")
        .select("userId", "movieId", *[pl.col(f).cast(pl.Float64) for f in FEATURES])
    )
    # Nulls become NaN so every feature column is a plain float.
    return out.with_columns(pl.col(FEATURES).fill_null(math.nan))


def attach_labels(
    features: pl.DataFrame, eval_ratings: pl.DataFrame, threshold: float = POSITIVE_THRESHOLD
) -> pl.DataFrame:
    """Add ``label``: 1 where the user liked the candidate in ``eval_ratings``."""
    liked = (
        eval_ratings.filter(pl.col("rating") >= threshold)
        .select("userId", "movieId")
        .unique()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("label"))
    )
    return features.join(
        liked, on=["userId", "movieId"], how="left", maintain_order="left"
    ).with_columns(pl.col("label").fill_null(0))


def candidate_recall(
    candidates: pl.DataFrame, eval_ratings: pl.DataFrame, threshold: float = POSITIVE_THRESHOLD
) -> float:
    """The mean, over users with likes in ``eval_ratings``, of the share of
    those likes that made the candidate list: the most any ranker can find."""
    liked = eval_ratings.filter(pl.col("rating") >= threshold).select("userId", "movieId").unique()
    per_user = (
        liked.join(
            candidates.select("userId", "movieId"),
            on=["userId", "movieId"],
            how="left",
            coalesce=False,
        )
        .group_by("userId")
        .agg((pl.col("movieId_right").is_not_null().sum() / pl.len()).alias("recall"))
    )
    return float(per_user["recall"].mean()) if per_user.height else 0.0
