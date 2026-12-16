"""Load and clean the MovieLens CSV files with polars.

The raw files are ``ratings.csv`` (userId, movieId, rating, timestamp),
``movies.csv`` (movieId, title, genres) and ``tags.csv`` (userId, movieId,
tag, timestamp). Loading gives every column a fixed type, turns Unix seconds
into UTC datetimes, pulls the release year out of the title, splits genres
into a list, and drops rows that would quietly distort training: repeated
(user, movie) pairs, ratings off the 0.5 to 5.0 half-star scale, and ratings
or tags for movies that are not in the catalogue.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

POSITIVE_THRESHOLD = 4.0
NO_GENRES = "(no genres listed)"

RATINGS_SCHEMA = {
    "userId": pl.Int32,
    "movieId": pl.Int32,
    "rating": pl.Float32,
    "timestamp": pl.Int64,
}
MOVIES_SCHEMA = {"movieId": pl.Int32, "title": pl.String, "genres": pl.String}
TAGS_SCHEMA = {"userId": pl.Int32, "movieId": pl.Int32, "tag": pl.String, "timestamp": pl.Int64}

# "Toy Story (1995)" -> 1995. Series are listed as "(2007-2013)"; the start
# year is used. Trailing spaces after the parenthesis occur in the raw file.
_YEAR_RE = r"\((\d{4})(?:[-–]\d{0,4})?\)\s*$"


@dataclass
class MovieLens:
    ratings: pl.DataFrame
    movies: pl.DataFrame
    tags: pl.DataFrame
    # What cleaning removed, by reason, so a surprising count shows up early.
    dropped: dict[str, int] = field(default_factory=dict)

    def positives(self, threshold: float = POSITIVE_THRESHOLD) -> pl.DataFrame:
        """Ratings at or above the threshold, treated as positive interactions."""
        return positives(self.ratings, threshold)

    def summary(self) -> dict[str, int]:
        return {
            "users": self.ratings["userId"].n_unique(),
            "movies": self.movies.height,
            "rated_movies": self.ratings["movieId"].n_unique(),
            "ratings": self.ratings.height,
            "positives": self.positives().height,
            "tags": self.tags.height,
        }


def _to_utc(col: str) -> pl.Expr:
    return pl.from_epoch(pl.col(col), time_unit="s").dt.replace_time_zone("UTC")


def read_movies(path: str | Path) -> pl.DataFrame:
    """movieId, title (year removed), year (nullable), genres (list of str)."""
    raw = pl.read_csv(path, schema=MOVIES_SCHEMA)
    return (
        raw.unique("movieId", keep="first", maintain_order=True)
        .with_columns(
            pl.col("title").str.extract(_YEAR_RE, 1).cast(pl.Int16).alias("year"),
            pl.col("title").str.replace(_YEAR_RE, "").str.strip_chars().alias("title"),
            pl.when(pl.col("genres") == NO_GENRES)
            .then(pl.lit([], dtype=pl.List(pl.String)))
            .otherwise(pl.col("genres").str.split("|"))
            .alias("genres"),
        )
        .select("movieId", "title", "year", "genres")
    )


def read_ratings(path: str | Path) -> pl.DataFrame:
    """userId, movieId, rating, ts (UTC datetime); no cleaning."""
    return (
        pl.read_csv(path, schema=RATINGS_SCHEMA)
        .with_columns(_to_utc("timestamp").alias("ts"))
        .drop("timestamp")
    )


def read_tags(path: str | Path) -> pl.DataFrame:
    """userId, movieId, tag (lower-cased, trimmed), ts; no other cleaning."""
    return (
        pl.read_csv(path, schema=TAGS_SCHEMA, quote_char='"')
        .with_columns(
            pl.col("tag").str.strip_chars().str.to_lowercase(),
            _to_utc("timestamp").alias("ts"),
        )
        .drop("timestamp")
    )


def clean_ratings(ratings: pl.DataFrame, movie_ids: pl.Series) -> tuple[pl.DataFrame, dict]:
    """Drop invalid ratings, unknown movies and repeated (user, movie) pairs.

    For a repeated pair the latest rating wins, as it is the user's current
    opinion. Ties on time keep the row that appears last in the file.
    """
    dropped = {}
    n = ratings.height
    on_scale = pl.col("rating").is_between(0.5, 5.0) & (
        (pl.col("rating") * 2).round() == pl.col("rating") * 2
    )
    ratings = ratings.filter(on_scale & pl.col("rating").is_not_null())
    dropped["ratings_off_scale"] = n - ratings.height

    n = ratings.height
    ratings = ratings.filter(pl.col("movieId").is_in(movie_ids.implode()))
    dropped["ratings_unknown_movie"] = n - ratings.height

    n = ratings.height
    ratings = (
        ratings.with_row_index("_row")
        .sort(["userId", "movieId", "ts", "_row"])
        .unique(["userId", "movieId"], keep="last", maintain_order=True)
        .drop("_row")
    )
    dropped["ratings_duplicate"] = n - ratings.height
    return ratings.sort(["ts", "userId", "movieId"]), dropped


def clean_tags(tags: pl.DataFrame, movie_ids: pl.Series) -> tuple[pl.DataFrame, dict]:
    """Drop empty tags, tags on unknown movies, and exact repeats."""
    n = tags.height
    tags = tags.filter(pl.col("tag").is_not_null() & (pl.col("tag") != ""))
    tags = tags.filter(pl.col("movieId").is_in(movie_ids.implode()))
    tags = tags.unique(["userId", "movieId", "tag"], keep="first", maintain_order=True)
    return tags.sort(["ts", "userId", "movieId"]), {"tags_dropped": n - tags.height}


def positives(ratings: pl.DataFrame, threshold: float = POSITIVE_THRESHOLD) -> pl.DataFrame:
    """Ratings at or above ``threshold``, as (userId, movieId, ts)."""
    return ratings.filter(pl.col("rating") >= threshold).select("userId", "movieId", "ts")


def load_movielens(data_dir: str | Path) -> MovieLens:
    """Read and clean ``ratings.csv``, ``movies.csv`` and ``tags.csv`` from a folder.

    The folder is the unzipped ``ml-32m`` directory, or one written by
    :mod:`shortlist.data.synthetic` for tests. ``tags.csv`` is optional.
    """
    data_dir = Path(data_dir)
    movies = read_movies(data_dir / "movies.csv")
    ids = movies["movieId"]
    ratings, dropped = clean_ratings(read_ratings(data_dir / "ratings.csv"), ids)
    tags_path = data_dir / "tags.csv"
    if tags_path.exists():
        tags, tag_dropped = clean_tags(read_tags(tags_path), ids)
        dropped |= tag_dropped
    else:
        tags = pl.DataFrame(
            schema={
                "userId": pl.Int32,
                "movieId": pl.Int32,
                "tag": pl.String,
                "ts": pl.Datetime("us", "UTC"),
            }
        )
    return MovieLens(ratings=ratings, movies=movies, tags=tags, dropped=dropped)
