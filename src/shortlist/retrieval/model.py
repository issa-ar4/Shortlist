"""The two-tower retrieval model.

The item tower turns a movie into a vector from its id, genres, tags and
release year. The user tower turns a user into a vector in the same space
from the movies they liked recently, pooled with attention, and a few
numbers about how they rate. A user's score for a movie is the dot product
of the two vectors, so every movie's vector can be computed ahead of time and
searched with a nearest-neighbour index, which is what makes the first stage
fast enough to cut tens of thousands of movies to a few hundred.

Both towers end with an L2 normalisation, so scores are cosine similarities
in [-1, 1], divided by a temperature before any softmax.

With ``item_bias`` on, each movie also has one learned number added to its
score for everyone. A cosine score has no direct way to say "this movie is
liked a lot, whoever you are": popularity has to be spread through the
directions of the vectors, and a user with no history, whose vector is the
same for everybody, can only point in one direction. The bias carries it
instead. It stays searchable with an inner-product index by appending it as
one more number to each movie's vector and a 1 to each user's
(:meth:`TwoTower.search_keys` and :meth:`TwoTower.search_queries`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from shortlist.retrieval.inputs import YEAR_BUCKETS, ItemInputs, UserInputs, Vocab


@dataclass(frozen=True)
class TowerConfig:
    dim: int = 64  # size of the output vectors both towers share
    id_dim: int = 64  # movie id embedding size, shared by both towers
    feature_dim: int = 16  # genre, tag and year embedding size
    hidden: int = 128
    history_len: int = 50
    heads: int = 2
    temperature: float = 0.05
    item_bias: bool = False
    # Share of training targets whose movie id is hidden from the item tower,
    # so it also learns to place a movie from its genres, tags and year alone,
    # as it must for a movie nobody has rated yet. 0 keeps every id.
    id_dropout: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.id_dim % self.heads:
            raise ValueError(f"id_dim {self.id_dim} must split evenly into {self.heads} heads")
        if min(self.dim, self.id_dim, self.feature_dim, self.hidden, self.history_len) <= 0:
            raise ValueError(f"sizes must be positive: {self}")
        if self.temperature <= 0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if not 0.0 <= self.id_dropout <= 1.0:
            raise ValueError(f"id_dropout must be in [0, 1], got {self.id_dropout}")


def _mlp(inp: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, out))


def _bag(num: int, dim: int) -> nn.EmbeddingBag:
    # A mean over the non-padding ids; a row of only padding gives zeros.
    return nn.EmbeddingBag(num + 1, dim, mode="mean", padding_idx=0)


class ItemTower(nn.Module):
    def __init__(self, vocab: Vocab, cfg: TowerConfig, movie_embedding: nn.Embedding) -> None:
        super().__init__()
        self.movie_embedding = movie_embedding
        self.genres = _bag(len(vocab.genres), cfg.feature_dim)
        self.tags = _bag(len(vocab.tags), cfg.feature_dim)
        self.year = nn.Embedding(YEAR_BUCKETS + 1, cfg.feature_dim, padding_idx=0)
        self.mlp = _mlp(cfg.id_dim + 3 * cfg.feature_dim, cfg.hidden, cfg.dim)

    def forward(self, items: ItemInputs) -> torch.Tensor:
        x = torch.cat(
            [
                self.movie_embedding(items.movie),
                self.genres(items.genres),
                self.tags(items.tags),
                self.year(items.year),
            ],
            dim=-1,
        )
        return F.normalize(self.mlp(x), dim=-1)


class AttentionPooling(nn.Module):
    """Learned queries attend over the history and summarise it in one vector.

    Each head has its own learned query, so one head can follow, say, the
    user's favourite genre while another follows what they watched last. A
    recency embedding is added to each movie by how many likes ago it was,
    letting the pooling weight recent tastes without being told to. A learned
    "no history" slot is always present, so a user with nothing liked yet
    still gets a well-defined vector rather than a softmax over nothing.
    """

    def __init__(self, dim: int, heads: int, history_len: int) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.recency = nn.Embedding(history_len, dim)
        self.empty = nn.Parameter(torch.zeros(1, 1, dim))
        self.query = nn.Parameter(torch.randn(heads, self.head_dim) / math.sqrt(self.head_dim))
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.weights: torch.Tensor | None = None  # last attention weights, for inspection

    def forward(self, movies: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``movies`` is ``[batch, len, dim]``, newest last; ``mask`` marks the real ones."""
        batch, length, dim = movies.shape
        ago = torch.arange(length - 1, -1, -1, device=movies.device)  # newest is 0 likes ago
        x = movies + self.recency(ago)
        x = torch.cat([self.empty.expand(batch, 1, dim), x], dim=1)
        mask = torch.cat([torch.ones(batch, 1, dtype=torch.bool, device=mask.device), mask], dim=1)

        k = self.key(x).view(batch, length + 1, self.heads, self.head_dim)
        v = self.value(x).view(batch, length + 1, self.heads, self.head_dim)
        scores = torch.einsum("blhd,hd->bhl", k, self.query) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # [batch, heads, len + 1]
        self.weights = weights.detach()
        pooled = torch.einsum("bhl,blhd->bhd", weights, v)
        return pooled.reshape(batch, dim)


class UserTower(nn.Module):
    def __init__(self, cfg: TowerConfig, movie_embedding: nn.Embedding) -> None:
        super().__init__()
        self.movie_embedding = movie_embedding
        self.pool = AttentionPooling(cfg.id_dim, cfg.heads, cfg.history_len)
        self.mlp = _mlp(cfg.id_dim + UserInputs.DENSE, cfg.hidden, cfg.dim)

    def forward(self, users: UserInputs) -> torch.Tensor:
        mask = users.history != 0
        pooled = self.pool(self.movie_embedding(users.history), mask)
        return F.normalize(self.mlp(torch.cat([pooled, users.dense], dim=-1)), dim=-1)


class TwoTower(nn.Module):
    """Both towers, sharing one movie id embedding.

    Sharing means a movie the user liked and the same movie as a candidate
    start from the same learned vector, which helps on data as sparse as
    ratings: every like trains the embedding from both sides.
    """

    def __init__(self, vocab: Vocab, cfg: TowerConfig = TowerConfig()) -> None:
        super().__init__()
        torch.manual_seed(cfg.seed)
        self.cfg = cfg
        self.vocab = vocab
        self.movie_embedding = nn.Embedding(vocab.num_movies + 1, cfg.id_dim, padding_idx=0)
        nn.init.normal_(self.movie_embedding.weight, std=0.1)
        with torch.no_grad():
            self.movie_embedding.weight[0].zero_()
        self.items = ItemTower(vocab, cfg, self.movie_embedding)
        self.users = UserTower(cfg, self.movie_embedding)
        self.bias = nn.Embedding(vocab.num_movies + 1, 1, padding_idx=0) if cfg.item_bias else None
        if self.bias is not None:
            nn.init.zeros_(self.bias.weight)

    def drop_ids(self, items: ItemInputs, generator: torch.Generator) -> ItemInputs:
        """``items`` with each movie id replaced by 0, the unknown id, with
        probability ``id_dropout``, while training. Id 0 has a fixed zero
        embedding and no bias, so a dropped movie is seen through its content
        alone, exactly as a movie with no ratings is at serving time."""
        p = self.cfg.id_dropout
        if not self.training or p == 0.0:
            return items
        keep = torch.rand(len(items), generator=generator) >= p
        return ItemInputs(items.movie * keep, items.genres, items.tags, items.year)

    def item_bias(self, items: ItemInputs) -> torch.Tensor:
        """Each movie's learned bias, ``[items]``; zeros when the model has none."""
        if self.bias is None:
            return torch.zeros(len(items))
        return self.bias(items.movie).squeeze(-1)

    def scores(
        self, user_vecs: torch.Tensor, item_vecs: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``[users, items]`` logits: cosine similarity over the temperature, plus
        each movie's bias when given."""
        logits = user_vecs @ item_vecs.T / self.cfg.temperature
        return logits if bias is None else logits + bias.unsqueeze(0)

    def forward(self, users: UserInputs, items: ItemInputs) -> torch.Tensor:
        return self.scores(self.users(users), self.items(items), self.item_bias(items))

    def search_keys(self, item_vecs: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """Movie vectors for an inner-product index whose scores equal :meth:`scores`."""
        return torch.cat([item_vecs / self.cfg.temperature, bias.unsqueeze(-1)], dim=-1)

    @staticmethod
    def search_queries(user_vecs: torch.Tensor) -> torch.Tensor:
        """User vectors to search :meth:`search_keys` with."""
        return torch.cat([user_vecs, torch.ones(len(user_vecs), 1)], dim=-1)

    @torch.no_grad()
    def encode_items(self, items: ItemInputs, batch: int = 4096) -> torch.Tensor:
        """Every movie's vector, computed in batches, in evaluation mode."""
        was_training = self.training
        self.eval()
        try:
            parts = [
                self.items(items.select(torch.arange(i, min(i + batch, len(items)))))
                for i in range(0, len(items), batch)
            ]
        finally:
            self.train(was_training)
        return torch.cat(parts) if parts else torch.zeros(0, self.cfg.dim)

    @torch.no_grad()
    def encode_bias(self, items: ItemInputs) -> torch.Tensor:
        return self.item_bias(items).detach()
