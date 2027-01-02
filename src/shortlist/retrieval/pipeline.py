"""Training examples from ratings, and the two-tower model as a recommender.

**Examples.** Every like becomes one example: the user as they were just
before that like (their earlier likes, most recent last, and their rating
counts and mean rating up to that moment) paired with a movie they liked
from then on. Each example's user side only looks backwards, so a user's
later taste never leaks into what the tower sees.

A user's first like is an example too, with an empty history. New users are
encoded from an empty history at recommendation time, so the model has to
learn what to do with one; without these examples it never sees that input.

With ``target_horizon`` 1 the target is the very next like. A larger horizon
picks the target at random from the next ``target_horizon`` likes. The
evaluation asks for everything a user likes over the next period, not just
the next movie, and a target drawn from a window teaches that broader task
instead of the order a user happened to rate in.

A heavy rater can have thousands of likes. Keeping only each user's most
recent ``max_per_user`` examples stops a few heavy raters from dominating
training and keeps memory bounded on MovieLens 32M; ``max_examples`` caps the
total with a seeded random sample.

**Recommending.** :class:`TwoTowerRecommender` has the same ``fit`` and
``recommend`` as the baselines, so the evaluation harness scores all of them
the same way. ``fit`` builds the feature tables from the ratings it is given,
makes the examples and trains. ``recommend`` encodes each user from their
whole history in the fitted data and returns the best-scoring movies they
haven't rated. A user the model has never seen is encoded from an empty
history, which the tower turns into a general taste vector. That is the
model's own answer for a new user, learned from first likes; nothing here
falls back to a popularity list.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta

import polars as pl
import torch

from shortlist.baselines.popular import seen_by_user
from shortlist.data.features import FeatureConfig, FeatureTables, build_features
from shortlist.data.load import POSITIVE_THRESHOLD
from shortlist.retrieval.ann import IndexConfig, ItemIndex
from shortlist.retrieval.inputs import ItemInputs, UserInputs, Vocab
from shortlist.retrieval.model import TowerConfig, TwoTower
from shortlist.retrieval.train import TrainConfig, TrainingData, TrainResult, train


@dataclass(frozen=True)
class ExampleConfig:
    min_history: int = 0  # earlier likes an example needs; 0 keeps each user's first like
    target_horizon: int = 1  # the target is drawn from this many likes from here on
    max_per_user: int | None = 200  # most recent examples kept per user
    max_examples: int | None = None  # random sample of this many, if set
    threshold: float = POSITIVE_THRESHOLD
    seed: int = 0

    def __post_init__(self) -> None:
        if self.min_history < 0:
            raise ValueError("min_history can't be negative")
        if self.target_horizon < 1:
            raise ValueError("target_horizon must be at least 1")
        for name in ("max_per_user", "max_examples"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive or None")


@dataclass
class Examples:
    """Plain lists, one entry per example, before they become tensors."""

    user_ids: list[int] = field(default_factory=list)
    histories: list[list[int]] = field(default_factory=list)
    n_ratings: list[int] = field(default_factory=list)
    n_positives: list[int] = field(default_factory=list)
    mean_rating: list[float | None] = field(default_factory=list)
    targets: list[int] = field(default_factory=list)  # movieIds

    def __len__(self) -> int:
        return len(self.targets)


def next_like_examples(ratings: pl.DataFrame, history_len: int, cfg: ExampleConfig) -> Examples:
    """One example per like, with everything about the user from before it."""
    if history_len <= 0:
        raise ValueError("history_len must be positive")
    liked = pl.col("rating") >= cfg.threshold
    rows = (
        ratings.sort("userId", "ts", "movieId")
        .with_columns(
            pl.int_range(pl.len()).over("userId").alias("n_before"),
            liked.cast(pl.Int32).cum_sum().over("userId").alias("likes_incl"),
            pl.col("rating").cum_sum().over("userId").alias("sum_incl"),
        )
        .filter(liked)
        .with_columns(
            (pl.col("likes_incl") - 1).alias("likes_before"),
            pl.when(pl.col("n_before") > 0)
            .then((pl.col("sum_incl") - pl.col("rating")) / pl.col("n_before"))
            .alias("mean_before"),
        )
        .group_by("userId", maintain_order=True)
        .agg("movieId", "n_before", "likes_before", "mean_before")
    )
    out = Examples()
    rng = random.Random(cfg.seed)
    for user, movies, n_before, likes_before, means in rows.iter_rows():
        picks = [j for j in range(len(movies)) if j >= cfg.min_history]
        if cfg.max_per_user is not None:
            picks = picks[-cfg.max_per_user :]
        for j in picks:
            out.user_ids.append(user)
            out.histories.append(movies[max(0, j - history_len) : j])
            out.n_ratings.append(n_before[j])
            out.n_positives.append(likes_before[j])
            out.mean_rating.append(means[j])
            end = min(len(movies), j + cfg.target_horizon)
            out.targets.append(movies[j if end - j == 1 else rng.randrange(j, end)])
    if cfg.max_examples is not None and len(out) > cfg.max_examples:
        keep = sorted(random.Random(cfg.seed).sample(range(len(out)), cfg.max_examples))
        out = Examples(*([lst[i] for i in keep] for lst in vars(out).values()))
    return out


def training_data(
    examples: Examples, vocab: Vocab, items: ItemInputs, history_len: int
) -> TrainingData:
    """Tensors for :func:`shortlist.retrieval.train.train`. Examples whose target
    isn't in the catalogue are dropped."""
    keep = [i for i, m in enumerate(examples.targets) if vocab.movie(m)]
    users = UserInputs.from_histories(
        [examples.histories[i] for i in keep],
        vocab,
        history_len,
        [examples.n_ratings[i] for i in keep],
        [examples.n_positives[i] for i in keep],
        [examples.mean_rating[i] for i in keep],
    )
    # Catalogue rows follow the vocabulary: movie index i is row i - 1.
    targets = torch.tensor([vocab.movie(examples.targets[i]) - 1 for i in keep], dtype=torch.long)
    return TrainingData(users, targets, items)


class TwoTowerRecommender:
    """The two-tower model behind the same interface as the baselines."""

    def __init__(
        self,
        movies: pl.DataFrame,
        tags: pl.DataFrame,
        tower: TowerConfig | None = None,
        training: TrainConfig | None = None,
        examples: ExampleConfig | None = None,
        log: Callable[[str], None] = lambda _: None,
        unrated_movies: str = "content",
    ) -> None:
        if unrated_movies not in ("content", "id"):
            raise ValueError(f"unrated_movies must be 'content' or 'id', got {unrated_movies!r}")
        self.unrated_movies = unrated_movies
        self.movies = movies
        self.tags = tags
        self.tower = tower or TowerConfig()
        self.training = training or TrainConfig()
        self.example_config = examples or ExampleConfig()
        self.log = log

    def fit(self, ratings: pl.DataFrame) -> TwoTowerRecommender:
        # Features from every rating given: the cutoff sits just after the last one.
        cutoff = ratings["ts"].max() + timedelta(microseconds=1)
        self.tables: FeatureTables = build_features(
            ratings,
            self.movies,
            self.tags,
            FeatureConfig(cutoff=cutoff, history_len=self.tower.history_len),
        )
        self.vocab = Vocab.from_tables(self.tables)
        self.items = ItemInputs.from_table(self.tables.items, self.vocab)
        if self.unrated_movies == "content":
            # A movie nobody rated in the data given never shows up as a target
            # or in a history, so its id embedding is never trained and is only
            # its random starting value. Encode it from its content alone.
            unrated = torch.tensor(
                (self.tables.items["n_ratings"] == 0).to_list(), dtype=torch.bool
            )
            self.items.movie[unrated] = 0
        examples = next_like_examples(ratings, self.tower.history_len, self.example_config)
        data = training_data(examples, self.vocab, self.items, self.tower.history_len)
        self.log(f"two_tower: {len(data)} examples, {len(self.items)} movies")
        self.model = TwoTower(self.vocab, self.tower)
        self.result: TrainResult = train(
            self.model, data, self.training, lambda e, loss: self.log(f"  epoch {e}: {loss:.4f}")
        )
        self.item_vecs = self.model.encode_items(self.items)
        self.item_bias = self.model.encode_bias(self.items)
        self.movie_ids = list(self.vocab.movie_ids)
        self.user_rows = {u: i for i, u in enumerate(self.tables.users["userId"].to_list())}
        self.seen = seen_by_user(ratings)
        self.ann: ItemIndex | None = None
        return self

    def build_index(self, config: IndexConfig) -> ItemIndex:
        """Put the item vectors in a FAISS index; ``recommend`` then searches it
        instead of scoring every movie."""
        keys = (
            self.model.search_keys(self.item_vecs, self.item_bias)
            if self.model.bias is not None
            else self.item_vecs
        )
        self.ann = ItemIndex.build(keys, self.movie_ids, config)
        return self.ann

    @torch.no_grad()
    def user_vectors(self, user_ids: Sequence[int]) -> torch.Tensor:
        """Each user encoded from their history in the fitted data; unknown
        users from an empty one."""
        users = self.tables.users
        rows = [self.user_rows.get(u) for u in user_ids]
        histories = [[] if r is None else users["history"][r].to_list() for r in rows]
        n_ratings = [0 if r is None else users["n_ratings"][r] for r in rows]
        n_likes = [0 if r is None else users["n_positives"][r] for r in rows]
        means = [None if r is None else users["mean_rating"][r] for r in rows]
        inputs = UserInputs.from_histories(
            histories, self.vocab, self.tower.history_len, n_ratings, n_likes, means
        )
        self.model.eval()
        return self.model.users(inputs)

    @torch.no_grad()
    def score_movies(self, user_ids: Sequence[int], movie_ids: Sequence[int]) -> torch.Tensor:
        """``[users, movies]`` scores of the given movies for the given users,
        each movie's bias included. A movie the model wasn't fitted with
        raises a KeyError."""
        index = {m: j for j, m in enumerate(self.movie_ids)}
        rows = torch.tensor([index[m] for m in movie_ids], dtype=torch.long)
        bias = self.item_bias[rows] if self.model.bias is not None else None
        return self.model.scores(self.user_vectors(user_ids), self.item_vecs[rows], bias)

    @torch.no_grad()
    def vectors_from_ratings(self, ratings: Sequence[pl.DataFrame]) -> torch.Tensor:
        """User vectors for people known only by their ratings (movieId,
        rating, ts), built the way a training user's are: their liked movies
        in time order as the history, and their counts and mean rating. No
        retraining is needed; the user tower just reads the new history."""
        histories, n_ratings, n_likes, means = [], [], [], []
        for r in ratings:
            liked = r.filter(pl.col("rating") >= POSITIVE_THRESHOLD).sort("ts", "movieId")
            histories.append(liked["movieId"].to_list())
            n_ratings.append(r.height)
            n_likes.append(liked.height)
            means.append(float(r["rating"].mean()) if r.height else None)
        inputs = UserInputs.from_histories(
            histories, self.vocab, self.tower.history_len, n_ratings, n_likes, means
        )
        self.model.eval()
        return self.model.users(inputs)

    def recommend_from(self, ratings: pl.DataFrame, k: int) -> list[int]:
        """For someone known only by ``ratings``: the top movies for the
        vector :meth:`vectors_from_ratings` gives them, skipping what they rated."""
        vec = self.vectors_from_ratings([ratings])
        scores = self.model.scores(vec, self.item_vecs, self.item_bias)[0]
        seen = set(ratings["movieId"].to_list())
        top = torch.topk(scores, min(len(self.movie_ids), k + len(seen))).indices.tolist()
        return [self.movie_ids[j] for j in top if self.movie_ids[j] not in seen][:k]

    def recommend_scored(
        self, user_ids: Sequence[int], k: int
    ) -> dict[int, list[tuple[int, float]]]:
        """Like :meth:`recommend`, with each movie's score: the logit the model
        gives it, which the ranker uses as a feature. Scores every movie
        exactly, ignoring any index."""
        out: dict[int, list[tuple[int, float]]] = {}
        for b in range(0, len(user_ids), 1024):
            chunk = list(user_ids[b : b + 1024])
            scores = self.model.scores(self.user_vectors(chunk), self.item_vecs, self.item_bias)
            for row, user in enumerate(chunk):
                seen = self.seen.get(user, set())
                take = min(len(self.movie_ids), k + len(seen))
                top = torch.topk(scores[row], take)
                picked = [
                    (self.movie_ids[j], float(v))
                    for v, j in zip(top.values.tolist(), top.indices.tolist(), strict=True)
                    if self.movie_ids[j] not in seen
                ]
                out[user] = picked[:k]
        return out

    def recommend(self, user_ids: Sequence[int], k: int) -> Mapping[int, list[int]]:
        out: dict[int, list[int]] = {}
        batch = 1024
        for b in range(0, len(user_ids), batch):
            chunk = list(user_ids[b : b + batch])
            if self.ann is not None:
                out |= self._recommend_ann(chunk, k)
                continue
            scores = self.model.scores(self.user_vectors(chunk), self.item_vecs, self.item_bias)
            # Take enough extra to skip past movies the user already rated.
            for row, user in enumerate(chunk):
                seen = self.seen.get(user, set())
                take = min(len(self.movie_ids), k + len(seen))
                top = torch.topk(scores[row], take).indices.tolist()
                out[user] = [self.movie_ids[j] for j in top if self.movie_ids[j] not in seen][:k]
        return out

    def _recommend_ann(self, users: list[int], k: int) -> dict[int, list[int]]:
        # Ask for enough extra to skip the movies a user already rated. One
        # search for the whole batch uses the batch's largest history.
        assert self.ann is not None
        extra = max((len(self.seen.get(u, ())) for u in users), default=0)
        queries = self.user_vectors(users)
        if self.model.bias is not None:
            queries = self.model.search_queries(queries)
        found = self.ann.search_ids(queries, k + extra)
        out = {}
        for user, ids in zip(users, found, strict=True):
            seen = self.seen.get(user, set())
            out[user] = [m for m in ids if m not in seen][:k]
        return out
