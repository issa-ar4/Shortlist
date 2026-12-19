"""Feature tables for users and movies, built from training-period data only.

Every model after this point reads its inputs from here: the two-tower model
pools a user's watch history and embeds a movie's genres, tags and year, and
the ranker uses popularity and rating statistics. Computing these once, from
one place, is what makes it possible to prove none of them sees the future.

The rule is simple. Anything learned from user behaviour (ratings, tags,
counts, histories) uses only rows timestamped before ``cutoff``, and never
uses held-out cold-start users. Facts that come with the catalogue itself
(title, release year, genres) are known on day one and can be used for every
movie, including ones nobody has rated yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl

from shortlist.data.load import POSITIVE_THRESHOLD
from shortlist.data.splits import Splits

HISTORY_LEN = 50
TOP_TAGS = 10
MIN_TAG_USERS = 2


class FeatureError(ValueError):
    """The inputs would let future or held-out data into the features."""


@dataclass(frozen=True)
class FeatureConfig:
    cutoff: datetime
    history_len: int = HISTORY_LEN
    top_tags: int = TOP_TAGS
    min_tag_users: int = MIN_TAG_USERS
    threshold: float = POSITIVE_THRESHOLD


@dataclass
class FeatureTables:
    """``users`` has one row per user with training ratings; ``items`` one per movie.

    users: userId, history (positively rated movieIds, oldest first, at most
    ``history_len``), history_ts (their times), n_ratings, n_positives,
    mean_rating, last_ts.

    items: movieId, year, genres, tags (up to ``top_tags`` most used), n_ratings,
    n_positives, mean_rating (null when unrated), popularity (share of training
    users who rated it positively, the same measure the evaluation harness uses).

    genre_vocab and tag_vocab list every genre and kept tag in a fixed order,
    so later models can turn them into ids.
    """

    users: pl.DataFrame
    items: pl.DataFrame
    genre_vocab: list[str]
    tag_vocab: list[str]
    config: FeatureConfig

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.users.write_parquet(out / "users.parquet")
        self.items.write_parquet(out / "items.parquet")
        cfg = self.config
        meta = {
            "cutoff": cfg.cutoff.isoformat(),
            "history_len": cfg.history_len,
            "top_tags": cfg.top_tags,
            "min_tag_users": cfg.min_tag_users,
            "threshold": cfg.threshold,
            "genre_vocab": self.genre_vocab,
            "tag_vocab": self.tag_vocab,
        }
        (out / "features.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, in_dir: str | Path) -> FeatureTables:
        d = Path(in_dir)
        meta = json.loads((d / "features.json").read_text())
        cfg = FeatureConfig(
            cutoff=datetime.fromisoformat(meta["cutoff"]),
            history_len=meta["history_len"],
            top_tags=meta["top_tags"],
            min_tag_users=meta["min_tag_users"],
            threshold=meta["threshold"],
        )
        return cls(
            users=pl.read_parquet(d / "users.parquet"),
            items=pl.read_parquet(d / "items.parquet"),
            genre_vocab=meta["genre_vocab"],
            tag_vocab=meta["tag_vocab"],
            config=cfg,
        )


def _before(df: pl.DataFrame, cutoff: datetime, exclude_users: pl.Series | None) -> pl.DataFrame:
    df = df.filter(pl.col("ts") < cutoff)
    if exclude_users is not None and exclude_users.len():
        df = df.filter(~pl.col("userId").is_in(exclude_users.implode()))
    return df


def user_table(ratings: pl.DataFrame, cfg: FeatureConfig) -> pl.DataFrame:
    """Watch history and rating statistics for each user with training ratings."""
    stats = ratings.group_by("userId").agg(
        pl.len().cast(pl.Int32).alias("n_ratings"),
        (pl.col("rating") >= cfg.threshold).sum().cast(pl.Int32).alias("n_positives"),
        pl.col("rating").mean().cast(pl.Float32).alias("mean_rating"),
        pl.col("ts").max().alias("last_ts"),
    )
    # Sorting by movieId after time makes ties on time come out the same
    # way on every run.
    history = (
        ratings.filter(pl.col("rating") >= cfg.threshold)
        .sort("userId", "ts", "movieId")
        .group_by("userId", maintain_order=True)
        .agg(
            pl.col("movieId").tail(cfg.history_len).alias("history"),
            pl.col("ts").tail(cfg.history_len).alias("history_ts"),
        )
    )
    empty_ids = pl.lit([], dtype=pl.List(ratings.schema["movieId"]))
    empty_ts = pl.lit([], dtype=pl.List(ratings.schema["ts"]))
    return (
        stats.join(history, on="userId", how="left")
        .with_columns(
            pl.col("history").fill_null(empty_ids),
            pl.col("history_ts").fill_null(empty_ts),
        )
        .select(
            "userId", "history", "history_ts", "n_ratings", "n_positives", "mean_rating", "last_ts"
        )
        .sort("userId")
    )


def tag_vocabulary(tags: pl.DataFrame, min_users: int) -> list[str]:
    """Tags applied by at least ``min_users`` different users, most used first.

    A tag only one person ever typed is mostly noise and would give a later
    model an embedding it can't learn.
    """
    counts = (
        tags.group_by("tag")
        .agg(pl.col("userId").n_unique().alias("users"))
        .filter(pl.col("users") >= min_users)
        .sort(["users", "tag"], descending=[True, False])
    )
    return counts["tag"].to_list()


def item_table(
    ratings: pl.DataFrame,
    movies: pl.DataFrame,
    tags: pl.DataFrame,
    tag_vocab: list[str],
    cfg: FeatureConfig,
) -> pl.DataFrame:
    """Content and popularity features for every movie in the catalogue."""
    users = ratings["userId"].n_unique()
    stats = ratings.group_by("movieId").agg(
        pl.len().cast(pl.Int32).alias("n_ratings"),
        (pl.col("rating") >= cfg.threshold).sum().cast(pl.Int32).alias("n_positives"),
        pl.col("rating").mean().cast(pl.Float32).alias("mean_rating"),
    )
    kept = pl.Series("tag", tag_vocab, dtype=pl.String)
    top = (
        tags.filter(pl.col("tag").is_in(kept.implode()))
        .group_by("movieId", "tag")
        .agg(pl.col("userId").n_unique().alias("uses"))
        .sort(["movieId", "uses", "tag"], descending=[False, True, False])
        .group_by("movieId", maintain_order=True)
        .agg(pl.col("tag").head(cfg.top_tags).alias("tags"))
    )
    return (
        movies.select("movieId", "year", "genres")
        .join(stats, on="movieId", how="left")
        .join(top, on="movieId", how="left")
        .with_columns(
            pl.col("n_ratings").fill_null(0),
            pl.col("n_positives").fill_null(0),
            pl.col("tags").fill_null(pl.lit([], dtype=pl.List(pl.String))),
            (pl.col("n_positives").fill_null(0).cast(pl.Float64) / max(users, 1)).alias(
                "popularity"
            ),
        )
        .select(
            "movieId",
            "year",
            "genres",
            "tags",
            "n_ratings",
            "n_positives",
            "mean_rating",
            "popularity",
        )
        .sort("movieId")
    )


def build_features(
    ratings: pl.DataFrame,
    movies: pl.DataFrame,
    tags: pl.DataFrame,
    config: FeatureConfig,
    exclude_users: pl.Series | None = None,
) -> FeatureTables:
    """Build both tables from the rows before ``config.cutoff``.

    ``ratings`` and ``tags`` may cover any period; rows at or after the cutoff
    are dropped here, as are rows from ``exclude_users`` (the cold-start
    users). Passing only the training split gives the same tables.
    """
    if config.history_len <= 0 or config.top_tags < 0 or config.min_tag_users < 1:
        raise ValueError(f"bad feature config: {config}")
    ratings = _before(ratings, config.cutoff, exclude_users)
    tags = _before(tags, config.cutoff, exclude_users)
    # Only tags from users the model is allowed to learn from count; a user
    # with no training ratings is either cold-start or unknown.
    tags = tags.join(ratings.select("userId").unique(), on="userId", how="semi")
    tag_vocab = tag_vocabulary(tags, config.min_tag_users)
    genre_vocab = sorted({g for gs in movies["genres"].to_list() for g in gs})
    tables = FeatureTables(
        users=user_table(ratings, config),
        items=item_table(ratings, movies, tags, tag_vocab, config),
        genre_vocab=genre_vocab,
        tag_vocab=tag_vocab,
        config=config,
    )
    check_no_leak(tables)
    return tables


def features_from_splits(
    splits: Splits, movies: pl.DataFrame, tags: pl.DataFrame, **options
) -> FeatureTables:
    """Features for training: the train split, cut off where validation starts."""
    config = FeatureConfig(cutoff=splits.config.val_start, **options)
    return build_features(splits.train, movies, tags, config, exclude_users=splits.cold_users)


def check_no_leak(tables: FeatureTables) -> None:
    """Raise FeatureError if any time in the user table is at or after the cutoff."""
    cutoff = tables.config.cutoff
    users = tables.users
    if users.height == 0:
        return
    last = users["last_ts"].max()
    if last is not None and last >= cutoff:
        raise FeatureError(f"a user's last rating is at {last}, not before {cutoff}")
    latest = users.select(pl.col("history_ts").list.max().max()).item()
    if latest is not None and latest >= cutoff:
        raise FeatureError(f"a watch history holds a rating at {latest}, not before {cutoff}")
