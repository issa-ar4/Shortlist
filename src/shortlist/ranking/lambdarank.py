"""The first ranker: LightGBM's LambdaRank over the ranking features.

Retrieval hands each user a few hundred candidates. The ranker reorders
them so the movies the user will like come first. LambdaRank trains
gradient-boosted trees on (user, candidate) pairs grouped by user, with a
loss that weights each pair of candidates by how much swapping them would
change NDCG, so it spends its effort on the top of each list, which is what
a user sees.

The pairs here come from ``bench/ranking_data.py``: candidates retrieved as
of the validation cutoff, labelled 1 if the user liked the movie during
validation. Users are split three ways by a hash of their id: most train the
trees, some decide when to stop adding trees, and the rest are held out to
measure NDCG@10. The test period stays untouched for the final comparison of
rankers.

LightGBM is imported only when a model is fitted, so the rest of this module
(the split and the metric) works without it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from shortlist.ranking.features import FEATURES

_HASH = 2654435761  # Knuth's multiplicative hash constant
_SPLIT_BUCKETS = 1000


def split_users(
    pairs: pl.DataFrame, fractions: tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 0
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Train, early-stopping and held-out pairs, every user in exactly one.

    A user's share is fixed by a hash of their id, so the split is the same
    on every machine and doesn't depend on row order.
    """
    if len(fractions) != 3 or any(f < 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError(f"fractions must be three shares adding to 1, got {fractions}")
    bucket = ((pl.col("userId").cast(pl.UInt64) * _HASH + seed * 7919) % 2**32) % _SPLIT_BUCKETS
    a = round(fractions[0] * _SPLIT_BUCKETS)
    b = a + round(fractions[1] * _SPLIT_BUCKETS)
    tagged = pairs.with_columns(_bucket=bucket)
    parts = (
        tagged.filter(pl.col("_bucket") < a),
        tagged.filter((pl.col("_bucket") >= a) & (pl.col("_bucket") < b)),
        tagged.filter(pl.col("_bucket") >= b),
    )
    return tuple(p.drop("_bucket") for p in parts)  # type: ignore[return-value]


def users_with_likes(pairs: pl.DataFrame) -> pl.DataFrame:
    """Only the users with at least one liked candidate. For the others every
    order is equally good, so they teach the ranker nothing and NDCG is
    undefined for them."""
    keep = pairs.group_by("userId").agg(pl.col("label").max()).filter(pl.col("label") > 0)
    return pairs.join(keep.select("userId"), on="userId", how="semi")


def _ideal_dcg(liked: int, k: int) -> float:
    return sum(1.0 / math.log2(i + 2) for i in range(min(liked, k)))


def ndcg_at_k(pairs: pl.DataFrame, score: str | pl.Expr, k: int = 10) -> float:
    """Mean NDCG@k over users with at least one liked candidate.

    Each user's candidates are ordered by ``score``, highest first, ties
    broken by movie id so the result doesn't depend on row order. Gains are
    the binary labels, discounted by log2 of the rank plus one, and each
    user's sum is divided by the best sum that user's liked candidates allow.
    Only the candidates count: a liked movie retrieval missed lowers
    candidate recall, not this number.
    """
    expr = pl.col(score) if isinstance(score, str) else score
    pairs = users_with_likes(pairs)
    if pairs.is_empty():
        return float("nan")
    ranked = (
        pairs.select("userId", "movieId", "label", expr.cast(pl.Float64).alias("_score"))
        .sort(["userId", "_score", "movieId"], descending=[False, True, False], nulls_last=True)
        .with_columns(_rank=pl.int_range(pl.len()).over("userId"))
    )
    per_user = ranked.group_by("userId").agg(
        dcg=(pl.col("label") / (pl.col("_rank") + 2).log(2)).filter(pl.col("_rank") < k).sum(),
        liked=pl.col("label").sum(),
    )
    ideal = np.array([_ideal_dcg(int(n), k) for n in per_user["liked"]])
    return float(np.mean(per_user["dcg"].to_numpy() / ideal))


@dataclass(frozen=True)
class LambdaRankConfig:
    num_leaves: int = 31
    learning_rate: float = 0.05
    max_trees: int = 2000
    min_child_samples: int = 50  # pairs a leaf must hold
    early_stopping_rounds: int = 50  # stop once this many trees bring no gain
    eval_at: int = 10  # the NDCG cutoff early stopping watches
    seed: int = 0


def _grouped(pairs: pl.DataFrame) -> pl.DataFrame:
    """Users with likes, each user's pairs together, as LightGBM's groups need."""
    return users_with_likes(pairs).sort("userId", maintain_order=True)


def _group_sizes(pairs: pl.DataFrame) -> np.ndarray:
    return pairs.group_by("userId", maintain_order=True).len()["len"].to_numpy()


class LambdaRankRanker:
    """A LightGBM booster with the lambdarank objective, on ``features``. It
    uses LightGBM's own training API rather than its scikit-learn wrapper, so
    scikit-learn isn't needed.

    Missing feature values (NaN) go to LightGBM as they are: each split
    learns which side they belong on.
    """

    def __init__(
        self, config: LambdaRankConfig = LambdaRankConfig(), features: Sequence[str] = FEATURES
    ) -> None:
        self.config = config
        self.features = list(features)
        self.model = None
        self.fit_seconds = 0.0

    def _matrix(self, pairs: pl.DataFrame) -> np.ndarray:
        return pairs.select(pl.col(f).cast(pl.Float64) for f in self.features).to_numpy()

    def fit(self, train: pl.DataFrame, valid: pl.DataFrame) -> LambdaRankRanker:
        """Fit on ``train``'s users, adding trees until NDCG on ``valid``'s
        users stops improving."""
        import lightgbm as lgb

        cfg = self.config
        train, valid = _grouped(train), _grouped(valid)
        if train.is_empty() or valid.is_empty():
            raise ValueError("training and early-stopping pairs both need a liked candidate")
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [cfg.eval_at],
            "learning_rate": cfg.learning_rate,
            "num_leaves": cfg.num_leaves,
            "min_data_in_leaf": cfg.min_child_samples,
            "seed": cfg.seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }
        dtrain = lgb.Dataset(
            self._matrix(train),
            label=train["label"].to_numpy(),
            group=_group_sizes(train),
            feature_name=self.features,
        )
        dvalid = lgb.Dataset(
            self._matrix(valid),
            label=valid["label"].to_numpy(),
            group=_group_sizes(valid),
            reference=dtrain,
        )
        start = time.perf_counter()
        self.model = lgb.train(
            params,
            dtrain,
            num_boost_round=cfg.max_trees,
            valid_sets=[dvalid],
            valid_names=["early_stopping"],
            callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
        )
        self.fit_seconds = time.perf_counter() - start
        return self

    @property
    def trees(self) -> int:
        """Trees kept: the best iteration early stopping found."""
        self._check_fitted()
        return int(self.model.best_iteration or self.model.num_trees())

    def predict(self, pairs: pl.DataFrame) -> np.ndarray:
        """A score for every pair, in the order given; higher ranks first."""
        self._check_fitted()
        return self.model.predict(self._matrix(pairs), num_iteration=self.trees)

    def score(self, pairs: pl.DataFrame, name: str = "lambdarank") -> pl.DataFrame:
        return pairs.with_columns(pl.Series(name, self.predict(pairs)))

    def importance(self) -> dict[str, float]:
        """Each feature's share of the total split gain, largest first."""
        self._check_fitted()
        gain = self.model.feature_importance(importance_type="gain", iteration=self.trees)
        total = float(gain.sum()) or 1.0
        shares = {f: float(g) / total for f, g in zip(self.features, gain, strict=True)}
        return dict(sorted(shares.items(), key=lambda kv: -kv[1]))

    def _check_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("fit the ranker first")
