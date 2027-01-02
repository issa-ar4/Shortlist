"""Item-to-item co-occurrence: people who liked this also liked that.

Two movies are similar when the same users liked both. For a user, every
movie they liked recently votes for its most similar movies, and the movies
with the most votes are recommended. This is the classic "customers who
bought this also bought" method, and the strongest simple baseline before
matrix factorization.

Similarity is cosine over users: ``both(i, j) / sqrt(liked(i) * liked(j))``,
where ``both`` counts users who liked both movies. Raw counts would make
every movie look most similar to the blockbusters; dividing by each movie's
own count corrects for that.

The full movie-by-movie matrix is too big to hold for MovieLens 32M (about
87,000 squared), so it is computed a block of columns at a time as a sparse
matrix product, and only each movie's ``neighbors`` most similar movies are
kept.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl
import torch

from shortlist.baselines.popular import MostPopular, seen_by_user
from shortlist.data.load import POSITIVE_THRESHOLD


class ItemCooccurrence:
    """Recommends movies similar to the ones a user liked most recently.

    ``neighbors`` similar movies are kept per movie. ``history_len`` of the
    user's most recent liked movies cast votes. Movies liked by fewer than
    ``min_likes`` training users are left out of the similarity table, since a
    similarity built on one or two users is mostly noise. Users with no usable
    history, and any slots co-occurrence can't fill, get the most popular
    movies instead.
    """

    def __init__(
        self,
        neighbors: int = 100,
        history_len: int = 50,
        min_likes: int = 1,
        block: int = 512,
        threshold: float = POSITIVE_THRESHOLD,
    ) -> None:
        if neighbors <= 0 or history_len <= 0 or min_likes <= 0 or block <= 0:
            raise ValueError("neighbors, history_len, min_likes and block must be positive")
        self.neighbors = neighbors
        self.history_len = history_len
        self.min_likes = min_likes
        self.block = block
        self.threshold = threshold

    def fit(self, train: pl.DataFrame) -> ItemCooccurrence:
        likes = train.filter(pl.col("rating") >= self.threshold).select("userId", "movieId", "ts")
        counts = likes.group_by("movieId").agg(pl.col("userId").n_unique().alias("n"))
        kept = counts.filter(pl.col("n") >= self.min_likes).sort("movieId")
        self.movie_ids: list[int] = kept["movieId"].to_list()
        self.index = {m: i for i, m in enumerate(self.movie_ids)}
        likes = likes.filter(pl.col("movieId").is_in(kept["movieId"].implode()))

        users = likes["userId"].unique().sort().to_list()
        user_index = {u: i for i, u in enumerate(users)}
        pairs = likes.select("userId", "movieId").unique()
        rows = torch.tensor([user_index[u] for u in pairs["userId"].to_list()], dtype=torch.long)
        cols = torch.tensor([self.index[m] for m in pairs["movieId"].to_list()], dtype=torch.long)
        self.nbr_ids, self.nbr_sims = self._neighbors(rows, cols, len(users), len(self.movie_ids))

        # Each user's most recent liked movies, oldest first; ties on time go
        # by movie ID so the result is repeatable.
        recent = (
            likes.sort("userId", "ts", "movieId")
            .group_by("userId", maintain_order=True)
            .agg(pl.col("movieId").tail(self.history_len))
        )
        self.history = {u: [self.index[m] for m in ms] for u, ms in recent.iter_rows()}
        self.seen = seen_by_user(train)
        self.popular = MostPopular(self.threshold, exclude_seen=False).fit(train)
        return self

    def _neighbors(
        self, rows: torch.Tensor, cols: torch.Tensor, n_users: int, n_items: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top ``neighbors`` items by cosine similarity, for every item."""
        k = min(self.neighbors, max(n_items - 1, 0))
        ids = torch.zeros(n_items, k, dtype=torch.long)
        sims = torch.zeros(n_items, k)
        if n_items == 0 or k == 0:
            return ids, sims
        ones = torch.ones(rows.numel())
        # items x users, liked = 1.
        likes = torch.sparse_coo_tensor(
            torch.stack([cols, rows]), ones, (n_items, n_users), check_invariants=True
        ).coalesce()
        liked = torch.zeros(n_items).index_add_(0, cols, ones)
        norm = liked.sqrt()
        for start in range(0, n_items, self.block):
            stop = min(start + self.block, n_items)
            # Columns start..stop of the co-occurrence matrix:
            # both[i, j] = number of users who liked item i and item j.
            block = likes.index_select(0, torch.arange(start, stop)).to_dense()  # j x users
            both = torch.sparse.mm(likes, block.t())  # items x (stop - start)
            sim = both / (norm[:, None] * norm[None, start:stop])
            sim[torch.arange(start, stop), torch.arange(stop - start)] = 0  # not itself
            top = _top_rows(sim, k)
            ids[start:stop] = top.t()
            sims[start:stop] = sim.gather(0, top).t()
        return ids, sims

    def similar(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        """The movies most similar to ``movie_id``, with their similarity."""
        i = self.index.get(movie_id)
        if i is None:
            return []
        out = []
        for j, s in zip(self.nbr_ids[i].tolist(), self.nbr_sims[i].tolist(), strict=True):
            if s > 0 and len(out) < k:
                out.append((self.movie_ids[j], s))
        return out

    def scores(self, user_id: int) -> torch.Tensor:
        """Each movie's summed similarity to the user's recent liked movies."""
        scores = torch.zeros(len(self.movie_ids), dtype=torch.float64)
        for i in self.history.get(user_id, []):
            scores.index_add_(0, self.nbr_ids[i], self.nbr_sims[i].double())
        return scores

    def recommend_from(self, ratings: pl.DataFrame, k: int) -> list[int]:
        """For someone known only by ``ratings`` (movieId, rating, ts): movies
        similar to the ones they liked, newest likes counting as the history
        a training user's would, then popular ones to fill the list."""
        liked = (
            ratings.filter(pl.col("rating") >= self.threshold)
            .sort("ts", "movieId")["movieId"]
            .to_list()
        )
        history = [self.index[m] for m in liked if m in self.index][-self.history_len :]
        return self._pick(self._scores_for(history), set(ratings["movieId"].to_list()), k)

    def _scores_for(self, history: list[int]) -> torch.Tensor:
        scores = torch.zeros(len(self.movie_ids), dtype=torch.float64)
        for i in history:
            scores.index_add_(0, self.nbr_ids[i], self.nbr_sims[i].double())
        return scores

    def _pick(self, scores: torch.Tensor, seen: set[int], k: int) -> list[int]:
        picked: list[int] = []
        if scores.numel():
            order = _top_rows(scores[:, None], scores.numel())[:, 0]
            for j in order.tolist():
                if len(picked) == k or scores[j] <= 0:
                    break
                m = self.movie_ids[j]
                if m not in seen:
                    picked.append(m)
        if len(picked) < k:
            picked += self.popular.top(k - len(picked), seen | set(picked))
        return picked

    def recommend(self, user_ids: Sequence[int], k: int) -> Mapping[int, list[int]]:
        out = {}
        for u in user_ids:
            seen = self.seen.get(u, set())
            scores = self.scores(u)
            picked: list[int] = []
            if scores.numel():
                order = _top_rows(scores[:, None], scores.numel())[:, 0]
                for j in order.tolist():
                    if len(picked) == k or scores[j] <= 0:
                        break
                    m = self.movie_ids[j]
                    if m not in seen:
                        picked.append(m)
            if len(picked) < k:
                picked += self.popular.top(k - len(picked), seen | set(picked))
            out[u] = picked
        return out


def _top_rows(x: torch.Tensor, k: int) -> torch.Tensor:
    """Row indices of the ``k`` largest values in each column, largest first.

    A stable sort keeps equal values in index order, so ties always go to the
    lower movie ID and results repeat exactly from run to run.
    """
    return torch.sort(x, dim=0, descending=True, stable=True).indices[:k]
