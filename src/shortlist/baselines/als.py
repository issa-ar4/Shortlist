"""Matrix factorization for implicit feedback, solved by alternating least squares.

Every user and every movie gets a vector of ``factors`` numbers, and a user's
score for a movie is the dot product of the two. ALS learns the vectors from
which movies each user liked, following Hu, Koren and Volinsky, "Collaborative
Filtering for Implicit Feedback Datasets" (2008):

- The target for every (user, movie) pair is 1 if the user liked it and 0
  otherwise. Every pair counts, not only the liked ones; a movie someone never
  rated is weak evidence they wouldn't want it.
- Liked pairs count more, with confidence ``1 + alpha``. Unrated pairs have
  confidence 1.
- The loss is the confidence-weighted squared error over all pairs, plus
  ``regularization`` times the squared length of every vector.

With the movie vectors fixed, each user's best vector is a small linear
solve, and the other way round, so ALS alternates between the two. Each half
step can only lower the loss.

The trick that makes this affordable is that the unrated pairs, which are
nearly all of them, contribute the same matrix ``Y^T Y`` to every user's
system. Only the user's own liked movies add anything on top:

    (Y^T Y + sum over liked i of alpha * y_i y_i^T + reg * I) x_u = (1 + alpha) * sum y_i

So the cost of an iteration grows with the number of liked pairs, not with
users times movies. Users are solved in batches as one batched linear solve.
A batch is padded to its longest liked list, and on MovieLens 32M the most
liked movies have tens of thousands of likes each, so batches are also capped
by their padded size to keep memory bounded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl
import torch

from shortlist.baselines.popular import MostPopular, seen_by_user
from shortlist.data.load import POSITIVE_THRESHOLD

# Most padded entries (rows times the longest liked list) solved at once. Each
# holds one vector, so 64 factors take about 1 GB.
MAX_CELLS = 4_000_000


class ALS:
    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.05,
        alpha: float = 10.0,
        iterations: int = 15,
        batch: int = 1024,
        seed: int = 0,
        threshold: float = POSITIVE_THRESHOLD,
    ) -> None:
        if factors <= 0 or iterations < 0 or batch <= 0:
            raise ValueError("factors and batch must be positive, iterations non-negative")
        if regularization < 0 or alpha < 0:
            raise ValueError("regularization and alpha must be non-negative")
        self.factors = factors
        self.regularization = regularization
        self.alpha = alpha
        self.iterations = iterations
        self.batch = batch
        self.seed = seed
        self.threshold = threshold
        self.losses: list[float] = []

    def fit(self, train: pl.DataFrame) -> ALS:
        likes = (
            train.filter(pl.col("rating") >= self.threshold)
            .select("userId", "movieId")
            .unique()
            .sort("userId", "movieId")
        )
        self.user_ids: list[int] = likes["userId"].unique().sort().to_list()
        self.movie_ids: list[int] = likes["movieId"].unique().sort().to_list()
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.movie_index = {m: i for i, m in enumerate(self.movie_ids)}
        users = torch.tensor([self.user_index[u] for u in likes["userId"].to_list()])
        items = torch.tensor([self.movie_index[m] for m in likes["movieId"].to_list()])
        self._users, self._items = users, items
        # Each side's liked lists, as (owner, other) pairs grouped by owner.
        self._by_user = _group(users, items, len(self.user_ids))
        self._by_item = _group(items, users, len(self.movie_ids))

        g = torch.Generator().manual_seed(self.seed)
        scale = 0.01
        self.user_factors = torch.randn(len(self.user_ids), self.factors, generator=g) * scale
        self.item_factors = torch.randn(len(self.movie_ids), self.factors, generator=g) * scale
        self.losses = []
        for _ in range(self.iterations):
            self.user_factors = self._solve(self.item_factors, self._by_user)
            self.item_factors = self._solve(self.user_factors, self._by_item)
            self.losses.append(self.loss())

        self.seen = seen_by_user(train)
        self.popular = MostPopular(self.threshold, exclude_seen=False).fit(train)
        return self

    def _solve(self, fixed: torch.Tensor, groups: list[torch.Tensor]) -> torch.Tensor:
        """Best vectors for every row of one side, with the other side fixed."""
        k = self.factors
        gram = fixed.T @ fixed + self.regularization * torch.eye(k)
        out = torch.zeros(len(groups), k)
        # Rows with similar numbers of liked items go together, so padding
        # wastes little.
        order = sorted(range(len(groups)), key=lambda r: len(groups[r]))
        for rows in _batches(order, [len(g) for g in groups], self.batch, MAX_CELLS):
            longest = max(len(groups[r]) for r in rows)
            if longest == 0:
                continue  # nothing liked: the best vector is zero
            idx = torch.zeros(len(rows), longest, dtype=torch.long)
            mask = torch.zeros(len(rows), longest)
            for b, r in enumerate(rows):
                n = len(groups[r])
                idx[b, :n] = groups[r]
                mask[b, :n] = 1.0
            # Zeroing the padding first keeps this a plain matrix product. A
            # three-way einsum with the mask can build a k x k block per entry.
            y = fixed[idx].mul_(mask.unsqueeze(-1))  # batch x longest x k
            a = gram + self.alpha * (y.transpose(1, 2) @ y)
            rhs = (1.0 + self.alpha) * y.sum(dim=1)
            out[rows] = torch.linalg.solve(a, rhs)
        return out

    def loss(self) -> float:
        """The training objective at the current vectors.

        Summing the error over every (user, movie) pair would be users times
        movies terms. Instead, the squared scores over all pairs come from the
        two small Gram matrices, and the liked pairs are corrected on top.
        """
        x, y = self.user_factors, self.item_factors
        all_pairs = torch.sum((x.T @ x) * (y.T @ y))  # sum of every score squared
        s = torch.sum(x[self._users] * y[self._items], dim=1)
        liked = torch.sum((1 + self.alpha) * (1 - s) ** 2 - s**2)
        reg = self.regularization * (x.square().sum() + y.square().sum())
        return float(all_pairs + liked + reg)

    def scores(self, user_id: int) -> torch.Tensor | None:
        """Every known movie's score for the user, or None for an unknown user."""
        u = self.user_index.get(user_id)
        if u is None:
            return None
        return self.item_factors @ self.user_factors[u]

    def fold_in(self, ratings: pl.DataFrame) -> torch.Tensor | None:
        """The vector a new user would get from ``ratings`` with the movie
        vectors held fixed: the same solve as one user's half of an ALS
        iteration, so no retraining is needed. None if they liked no movie
        the model knows."""
        liked = ratings.filter(pl.col("rating") >= self.threshold)["movieId"].unique().to_list()
        idx = [self.movie_index[m] for m in liked if m in self.movie_index]
        if not idx:
            return None
        y = self.item_factors[torch.tensor(idx)]
        k = self.factors
        if getattr(self, "_gram", None) is None or self._gram.shape[0] != k:
            self._gram = self.item_factors.T @ self.item_factors + self.regularization * torch.eye(
                k
            )
        a = self._gram + self.alpha * (y.T @ y)
        return torch.linalg.solve(a, (1.0 + self.alpha) * y.sum(dim=0))

    def recommend_from(self, ratings: pl.DataFrame, k: int) -> list[int]:
        """For someone known only by ``ratings`` (movieId, rating, ts): the
        top movies for their folded-in vector, then popular ones to fill."""
        seen = set(ratings["movieId"].to_list())
        vec = self.fold_in(ratings)
        picked: list[int] = []
        if vec is not None:
            order = torch.sort(self.item_factors @ vec, descending=True, stable=True).indices
            for j in order.tolist():
                if len(picked) == k:
                    break
                m = self.movie_ids[j]
                if m not in seen:
                    picked.append(m)
        if len(picked) < k:
            picked += self.popular.top(k - len(picked), seen | set(picked))
        return picked

    def recommend(self, user_ids: Sequence[int], k: int) -> Mapping[int, list[int]]:
        out = {}
        for user in user_ids:
            seen = self.seen.get(user, set())
            picked: list[int] = []
            scores = self.scores(user)
            if scores is not None:
                order = torch.sort(scores, descending=True, stable=True).indices.tolist()
                for j in order:
                    if len(picked) == k:
                        break
                    m = self.movie_ids[j]
                    if m not in seen:
                        picked.append(m)
            if len(picked) < k:
                picked += self.popular.top(k - len(picked), seen | set(picked))
            out[user] = picked
        return out


def _batches(order: list[int], sizes: list[int], batch: int, max_cells: int) -> list[list[int]]:
    """Split ``order``, sorted by size, into runs of at most ``batch`` rows and
    ``max_cells`` padded entries. A row too big for the cap goes alone."""
    out: list[list[int]] = []
    for r in order:
        # Sizes only grow, so the newest row is always the longest.
        if out and len(out[-1]) < batch and (len(out[-1]) + 1) * sizes[r] <= max_cells:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def _group(owners: torch.Tensor, others: torch.Tensor, n: int) -> list[torch.Tensor]:
    """For each owner 0..n-1, the tensor of others paired with it."""
    order = torch.argsort(owners, stable=True)
    counts = torch.bincount(owners, minlength=n).tolist()
    return list(torch.split(others[order], counts))
