"""Turn the feature tables into the integer tensors the towers read.

Every id here starts at 1. Index 0 is padding everywhere: an empty slot in a
user's history, a movie with fewer genres or tags than the widest one, or a
year nobody knows. Embedding tables keep row 0 at zero and never train it, so
padding adds nothing to any sum or average.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl
import torch

from shortlist.data.features import FeatureTables

YEAR_START = 1900
YEAR_BUCKET = 5  # years per bucket
YEAR_BUCKETS = (2030 - YEAR_START) // YEAR_BUCKET


def year_bucket(year: int | None) -> int:
    """1 for 1900-1904 and so on; earlier and later years go to the end buckets, unknown to 0."""
    if year is None:
        return 0
    return 1 + min(max((year - YEAR_START) // YEAR_BUCKET, 0), YEAR_BUCKETS - 1)


@dataclass(frozen=True)
class Vocab:
    """Ids for movies, genres and tags, fixed from the training feature tables."""

    movie_ids: tuple[int, ...]
    genres: tuple[str, ...]
    tags: tuple[str, ...]

    @classmethod
    def from_tables(cls, tables: FeatureTables) -> Vocab:
        return cls(
            movie_ids=tuple(tables.items["movieId"].to_list()),
            genres=tuple(tables.genre_vocab),
            tags=tuple(tables.tag_vocab),
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "_movie", {m: i + 1 for i, m in enumerate(self.movie_ids)})
        object.__setattr__(self, "_genre", {g: i + 1 for i, g in enumerate(self.genres)})
        object.__setattr__(self, "_tag", {t: i + 1 for i, t in enumerate(self.tags)})

    @property
    def num_movies(self) -> int:
        return len(self.movie_ids)

    def movie(self, movie_id: int) -> int:
        """A movie's index, or 0 for one the vocabulary doesn't know."""
        return self._movie.get(movie_id, 0)  # type: ignore[attr-defined]

    def genre(self, name: str) -> int:
        return self._genre.get(name, 0)  # type: ignore[attr-defined]

    def tag(self, name: str) -> int:
        return self._tag.get(name, 0)  # type: ignore[attr-defined]


def _pad(rows: Sequence[Sequence[int]], width: int | None = None) -> torch.Tensor:
    width = max((len(r) for r in rows), default=0) if width is None else width
    out = torch.zeros(len(rows), max(width, 1), dtype=torch.long)
    for i, r in enumerate(rows):
        if r:
            out[i, : len(r)] = torch.tensor(r[:width], dtype=torch.long)
    return out


@dataclass
class ItemInputs:
    """One row per movie: its index, padded genre and tag ids, and year bucket."""

    movie: torch.Tensor  # [n]
    genres: torch.Tensor  # [n, max_genres]
    tags: torch.Tensor  # [n, max_tags]
    year: torch.Tensor  # [n]

    @classmethod
    def from_table(cls, items: pl.DataFrame, vocab: Vocab) -> ItemInputs:
        return cls(
            movie=torch.tensor([vocab.movie(m) for m in items["movieId"].to_list()]),
            genres=_pad([[vocab.genre(g) for g in gs] for gs in items["genres"].to_list()]),
            tags=_pad([[vocab.tag(t) for t in ts] for ts in items["tags"].to_list()]),
            year=torch.tensor([year_bucket(y) for y in items["year"].to_list()]),
        )

    def __len__(self) -> int:
        return self.movie.numel()

    def select(self, rows: torch.Tensor) -> ItemInputs:
        return ItemInputs(self.movie[rows], self.genres[rows], self.tags[rows], self.year[rows])


@dataclass
class UserInputs:
    """One row per user: recent liked movies, most recent last, and three numbers.

    ``history`` is right-aligned: the newest movie is in the last column and
    padding fills the front, so a column's distance from the end is how many
    likes ago that movie was.
    """

    history: torch.Tensor  # [n, history_len]
    dense: torch.Tensor  # [n, 3]: log counts of ratings and likes, mean rating

    DENSE = 3

    @classmethod
    def from_histories(
        cls,
        histories: Sequence[Sequence[int]],
        vocab: Vocab,
        history_len: int,
        n_ratings: Sequence[int] | None = None,
        n_positives: Sequence[int] | None = None,
        mean_rating: Sequence[float | None] | None = None,
    ) -> UserInputs:
        n = len(histories)
        hist = torch.zeros(n, history_len, dtype=torch.long)
        for i, h in enumerate(histories):
            ids = [vocab.movie(m) for m in h][-history_len:]
            if ids:
                hist[i, history_len - len(ids) :] = torch.tensor(ids)
        ratings = n_ratings or [len(h) for h in histories]
        likes = n_positives or [len(h) for h in histories]
        means = mean_rating or [None] * n
        dense = torch.tensor(
            [
                # Ratings are on a 0.5-5 scale; centred on 3 so an unknown mean is 0.
                [math.log1p(r), math.log1p(p), 0.0 if m is None else (m - 3.0) / 2.0]
                for r, p, m in zip(ratings, likes, means, strict=True)
            ],
            dtype=torch.float32,
        )
        return cls(hist, dense.view(n, cls.DENSE))

    @classmethod
    def from_table(cls, users: pl.DataFrame, vocab: Vocab, history_len: int) -> UserInputs:
        return cls.from_histories(
            users["history"].to_list(),
            vocab,
            history_len,
            users["n_ratings"].to_list(),
            users["n_positives"].to_list(),
            users["mean_rating"].to_list(),
        )

    def __len__(self) -> int:
        return self.history.shape[0]

    def select(self, rows: torch.Tensor) -> UserInputs:
        return UserInputs(self.history[rows], self.dense[rows])
