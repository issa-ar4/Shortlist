"""The second ranker: a DCN-v2 network over the ranking features.

DCN-v2 (Wang et al., 2021) is a deep network with a cross network in front.
Each cross layer computes ``x_{l+1} = x_0 * (W_l x_l + b_l) + x_l``: an
element-wise product with the original input, so layer l can represent
feature interactions up to degree l + 1, such as "this movie's genres match
the user's favourite and it is recent", without anyone writing the product
by hand. A plain MLP can approximate such products too, but needs much more
width and data to do it. The stacked form feeds the cross network's output
into an MLP; the parallel form runs both on the input and joins them.

Inputs are the ranking features, standardised with the training users'
means and spreads. A missing value becomes 0 (the mean) plus a 1 in an extra
column for that feature, so the network can tell "average" from "unknown".

Training is listwise by default: for each user, a softmax over their
candidates' scores, with the loss the negative log-probability given to the
movies they liked. Like LambdaRank, it cares about the order within each
user's list, not about the absolute scores. Pointwise binary cross-entropy is
there for comparison. Epochs stop when NDCG@10 on the early-stopping users
hasn't improved for ``patience`` epochs, and the best epoch's weights are
kept.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import nn

from shortlist.ranking.features import FEATURES
from shortlist.ranking.lambdarank import ndcg_at_k, users_with_likes


@dataclass(frozen=True)
class DCNConfig:
    cross_layers: int = 3
    deep_layers: tuple[int, ...] = (128, 64)
    low_rank: int | None = None  # rank of each cross layer's W; None means full
    structure: str = "stacked"  # or "parallel"
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 30
    patience: int = 4  # epochs without a better early-stopping NDCG before stopping
    users_per_batch: int = 64
    loss: str = "listwise"  # or "pointwise"
    eval_at: int = 10
    seed: int = 0

    def __post_init__(self) -> None:
        if self.structure not in ("stacked", "parallel"):
            raise ValueError(f"structure must be stacked or parallel, not {self.structure!r}")
        if self.loss not in ("listwise", "pointwise"):
            raise ValueError(f"loss must be listwise or pointwise, not {self.loss!r}")
        if self.cross_layers < 0 or self.epochs < 1 or self.patience < 1:
            raise ValueError(f"bad settings: {self}")


class FeatureScaler:
    """Standardises features with the means and spreads of the pairs it was
    fitted on, and adds a 0/1 column for each feature that had missing
    values there."""

    def __init__(self, features: Sequence[str]) -> None:
        self.features = list(features)

    def fit(self, pairs: pl.DataFrame) -> FeatureScaler:
        x = self._raw(pairs)
        missing = np.isnan(x)
        with np.errstate(invalid="ignore"):
            self.mean = np.nan_to_num(np.nanmean(np.where(missing, np.nan, x), axis=0))
            std = np.nan_to_num(np.nanstd(np.where(missing, np.nan, x), axis=0))
        self.std = np.where(std > 1e-12, std, 1.0)
        self.flagged = [i for i in range(len(self.features)) if missing[:, i].any()]
        return self

    @property
    def width(self) -> int:
        return len(self.features) + len(self.flagged)

    def _raw(self, pairs: pl.DataFrame) -> np.ndarray:
        return pairs.select(pl.col(f).cast(pl.Float64) for f in self.features).to_numpy()

    def transform(self, pairs: pl.DataFrame) -> np.ndarray:
        x = self._raw(pairs)
        missing = np.isnan(x)
        z = np.where(missing, 0.0, (x - self.mean) / self.std)
        flags = missing[:, self.flagged].astype(np.float64)
        return np.concatenate([z, flags], axis=1).astype(np.float32)


class CrossLayer(nn.Module):
    """One DCN-v2 cross layer: ``x0 * (W x + b) + x``, with W full or the
    product of two thin matrices (low rank), which saves parameters when
    the input is wide."""

    def __init__(self, dim: int, rank: int | None = None) -> None:
        super().__init__()
        if rank is None or rank >= dim:
            self.w = nn.Linear(dim, dim)
        else:
            self.w = nn.Sequential(nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim))

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x0 * self.w(x) + x


def _mlp(dim: int, layers: Sequence[int], dropout: float) -> tuple[nn.Module, int]:
    parts: list[nn.Module] = []
    for width in layers:
        parts += [nn.Linear(dim, width), nn.ReLU(), nn.Dropout(dropout)]
        dim = width
    return nn.Sequential(*parts), dim


class DCNv2(nn.Module):
    """Cross layers and an MLP, stacked or side by side, ending in one score."""

    def __init__(self, dim: int, cfg: DCNConfig) -> None:
        super().__init__()
        self.structure = cfg.structure
        self.cross = nn.ModuleList(CrossLayer(dim, cfg.low_rank) for _ in range(cfg.cross_layers))
        deep_in = dim
        self.deep, deep_out = _mlp(deep_in, cfg.deep_layers, cfg.dropout)
        out_dim = deep_out if cfg.structure == "stacked" else dim + deep_out
        self.head = nn.Linear(out_dim, 1)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for layer in self.cross:
            x = layer(x0, x)
        if self.structure == "stacked":
            out = self.deep(x)
        else:
            out = torch.cat([x, self.deep(x0)], dim=-1)
        return self.head(out).squeeze(-1)


@dataclass
class _Lists:
    """Pairs grouped by user and padded to the longest list."""

    x: torch.Tensor  # [users, candidates, width]
    labels: torch.Tensor  # [users, candidates]
    mask: torch.Tensor  # [users, candidates], True for real candidates


def _lists(x: np.ndarray, users: np.ndarray, labels: np.ndarray) -> _Lists:
    order = np.argsort(users, kind="stable")
    users, x, labels = users[order], x[order], labels[order]
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    sizes = np.diff(np.r_[starts, len(users)])
    n, c = len(starts), int(sizes.max())
    xs = np.zeros((n, c, x.shape[1]), np.float32)
    ys = np.zeros((n, c), np.float32)
    mask = np.zeros((n, c), bool)
    row = np.repeat(np.arange(n), sizes)
    col = np.arange(len(users)) - np.repeat(starts, sizes)
    xs[row, col], ys[row, col], mask[row, col] = x, labels, True
    return _Lists(torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(mask))


@dataclass
class Epoch:
    epoch: int
    loss: float
    ndcg: float  # early-stopping users' NDCG@eval_at after this epoch


class DCNRanker:
    """Fits a DCN-v2 network on ranking pairs and scores new ones."""

    def __init__(self, config: DCNConfig = DCNConfig(), features: Sequence[str] = FEATURES) -> None:
        self.config = config
        self.features = list(features)
        self.model: DCNv2 | None = None
        self.history: list[Epoch] = []
        self.best_epoch = 0
        self.fit_seconds = 0.0

    def fit(self, train: pl.DataFrame, valid: pl.DataFrame) -> DCNRanker:
        cfg = self.config
        train, valid = users_with_likes(train), users_with_likes(valid)
        if train.is_empty() or valid.is_empty():
            raise ValueError("training and early-stopping pairs both need a liked candidate")
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        self.scaler = FeatureScaler(self.features).fit(train)
        lists = _lists(
            self.scaler.transform(train),
            train["userId"].to_numpy(),
            train["label"].to_numpy().astype(np.float32),
        )
        self.model = DCNv2(self.scaler.width, cfg)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        best, best_state, waited = -1.0, None, 0
        start = time.perf_counter()
        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            order = rng.permutation(lists.x.shape[0])
            total, batches = 0.0, 0
            for i in range(0, len(order), cfg.users_per_batch):
                idx = torch.from_numpy(order[i : i + cfg.users_per_batch])
                loss = self._loss(lists.x[idx], lists.labels[idx], lists.mask[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total, batches = total + loss.item(), batches + 1
            ndcg = ndcg_at_k(self.score(valid, "_dcn"), "_dcn", cfg.eval_at)
            self.history.append(Epoch(epoch, total / batches, ndcg))
            if ndcg > best:
                best, waited, self.best_epoch = ndcg, 0, epoch
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                waited += 1
                if waited >= cfg.patience:
                    break
        self.model.load_state_dict(best_state)
        self.fit_seconds = time.perf_counter() - start
        return self

    def _loss(self, x: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        if self.config.loss == "pointwise":
            return nn.functional.binary_cross_entropy_with_logits(logits[mask], labels[mask])
        logp = torch.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=1)
        liked = labels * mask
        per_user = -(liked * logp.masked_fill(~mask, 0.0)).sum(1) / liked.sum(1).clamp(min=1)
        return per_user.mean()

    @torch.no_grad()
    def predict(self, pairs: pl.DataFrame, batch: int = 65536) -> np.ndarray:
        """A score for every pair, in the order given; higher ranks first."""
        if self.model is None:
            raise RuntimeError("fit the ranker first")
        self.model.eval()
        x = torch.from_numpy(self.scaler.transform(pairs))
        out = [self.model(x[i : i + batch]) for i in range(0, len(x), batch)]
        return torch.cat(out).numpy() if out else np.zeros(0, np.float32)

    def score(self, pairs: pl.DataFrame, name: str = "dcn") -> pl.DataFrame:
        return pairs.with_columns(pl.Series(name, self.predict(pairs)))

    @property
    def parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters()) if self.model else 0
