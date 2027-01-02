"""Scoring recommendations of new movies, known only by their content.

A movie nobody has rated yet has no behaviour to learn from: only its
genres, tags and release year. The question is whether a model can still
put it in front of the people who will like it.

The setup is the same for every scorer:

- A set of movies is made "new": every rating of them is removed from the
  data the models learn from. Two ways are offered. ``held_out`` picks a
  random share of movies, which works on any data, synthetic included.
  ``first_rated_in_test`` takes the movies whose first rating anywhere falls
  in the test period, which on MovieLens is the real case of a release
  nobody had seen at training time.
- The models learn from train and validation, without the new movies.
- Every user with a history there who liked a new movie in the test period
  is scored: all new movies are ranked for them, and Recall@k and NDCG@k
  count how many of the new movies they liked land near the top. Ranking
  only among new movies isolates the question; in a real feed they would
  also compete with the catalogue.

A random order is the floor, and its expected recall is exactly ``k`` over
the number of new movies. A genre-affinity heuristic, which scores a movie
by how often the user liked its genres, is the simple content baseline a
learned model has to beat.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import polars as pl

from shortlist.data.load import POSITIVE_THRESHOLD
from shortlist.eval import metrics

NEW_MOVIE_MODES = ("held_out", "first_rated_in_test")


def _hash_share(movie_id: int, seed: int) -> float:
    digest = hashlib.blake2b(f"{seed}:{movie_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def new_movie_ids(
    ratings: pl.DataFrame,
    mode: str,
    test_start: datetime,
    fraction: float = 0.1,
    seed: int = 0,
) -> list[int]:
    """The movies to treat as new, sorted. ``held_out`` picks about
    ``fraction`` of the rated movies by a hash of their id, so the choice is
    the same on every run; ``first_rated_in_test`` picks those first rated
    on or after ``test_start``."""
    if mode == "held_out":
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"fraction must be in (0, 1), got {fraction}")
        ids = ratings["movieId"].unique().sort().to_list()
        return [m for m in ids if _hash_share(m, seed) < fraction]
    if mode == "first_rated_in_test":
        first = ratings.group_by("movieId").agg(pl.col("ts").min())
        return first.filter(pl.col("ts") >= test_start)["movieId"].sort().to_list()
    raise ValueError(f"mode must be one of {NEW_MOVIE_MODES}, got {mode!r}")


@dataclass(frozen=True)
class NewMovieTask:
    history: pl.DataFrame  # train and validation ratings, with no new movie in them
    new_movies: list[int]
    later_likes: dict[int, frozenset[int]]  # user -> the new movies they liked in test


def new_movie_task(
    history: pl.DataFrame,
    test: pl.DataFrame,
    new_movies: Sequence[int],
    threshold: float = POSITIVE_THRESHOLD,
) -> NewMovieTask:
    new = pl.Series(list(new_movies), dtype=pl.Int64)
    kept = history.filter(~pl.col("movieId").cast(pl.Int64).is_in(new.implode()))
    known = kept["userId"].unique().implode()
    liked = test.filter(
        (pl.col("rating") >= threshold)
        & pl.col("movieId").cast(pl.Int64).is_in(new.implode())
        & pl.col("userId").is_in(known)
    )
    later = {
        int(u): frozenset(int(m) for m in ms)
        for u, ms in liked.group_by("userId").agg(pl.col("movieId").unique()).iter_rows()
    }
    return NewMovieTask(kept, sorted(int(m) for m in new_movies), later)


class GenreAffinity:
    """Scores a movie by the share of the user's liked movies that share each
    of its genres, averaged over its genres. A movie with no genre scores 0."""

    def __init__(self, movies: pl.DataFrame, threshold: float = POSITIVE_THRESHOLD) -> None:
        self.genres = {
            int(m): [g for g in (gs or []) if g and g != "(no genres listed)"]
            for m, gs in movies.select("movieId", "genres").iter_rows()
        }
        self.threshold = threshold

    def fit(self, history: pl.DataFrame) -> GenreAffinity:
        self.share: dict[int, dict[str, float]] = {}
        liked = history.filter(pl.col("rating") >= self.threshold).select("userId", "movieId")
        for (user,), rows in liked.group_by("userId"):
            counts: dict[str, int] = {}
            ms = rows["movieId"].to_list()
            for m in ms:
                for g in self.genres.get(int(m), []):
                    counts[g] = counts.get(g, 0) + 1
            self.share[int(user)] = {g: c / len(ms) for g, c in counts.items()}
        return self

    def score(self, users: Sequence[int], movies: Sequence[int]) -> list[list[float]]:
        out = []
        for u in users:
            share = self.share.get(u, {})
            row = []
            for m in movies:
                gs = self.genres.get(m, [])
                row.append(sum(share.get(g, 0.0) for g in gs) / len(gs) if gs else 0.0)
            out.append(row)
        return out


Scorer = Callable[[Sequence[int], Sequence[int]], Sequence[Sequence[float]]]


@dataclass(frozen=True)
class NewMovieRow:
    scorer: str
    users: int
    recall: Mapping[int, float]
    ndcg: Mapping[int, float]


def evaluate_new_movies(
    scorers: Mapping[str, Scorer],
    task: NewMovieTask,
    ks: Sequence[int] = (10, 50),
    batch: int = 1024,
) -> list[NewMovieRow]:
    """Each scorer ranks every new movie for every scored user. A scorer
    takes user ids and movie ids and returns one row of scores per user;
    ties go to the lower movie id. The first row is the random order's
    expected recall."""
    users = sorted(task.later_likes)
    if not users:
        raise ValueError("no user liked a new movie in the test period")
    ks = tuple(sorted(set(ks)))
    n = len(task.new_movies)
    rows = [NewMovieRow("random order (expected)", len(users), {k: min(k, n) / n for k in ks}, {})]
    for name, score in scorers.items():
        recall = {k: 0.0 for k in ks}
        ndcg = {k: 0.0 for k in ks}
        for b in range(0, len(users), batch):
            chunk = users[b : b + batch]
            for u, s in zip(chunk, score(chunk, task.new_movies), strict=True):
                order = sorted(range(n), key=lambda j: (-float(s[j]), task.new_movies[j]))
                recs = [task.new_movies[j] for j in order[: ks[-1]]]
                for k in ks:
                    recall[k] += metrics.recall_at_k(recs, task.later_likes[u], k)
                    ndcg[k] += metrics.ndcg_at_k(recs, task.later_likes[u], k)
        count = len(users)
        rows.append(
            NewMovieRow(
                name,
                count,
                {k: v / count for k, v in recall.items()},
                {k: v / count for k, v in ndcg.items()},
            )
        )
    return rows


def new_movie_table(rows: Sequence[NewMovieRow]) -> str:
    ks = sorted(rows[0].recall)
    head = ["scorer"] + [f"Recall@{k}" for k in ks] + [f"NDCG@{k}" for k in ks]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r.scorer] + [f"{r.recall[k]:.4f}" for k in ks]
        cells += [f"{r.ndcg[k]:.4f}" if r.ndcg else "n/a" for k in ks]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
