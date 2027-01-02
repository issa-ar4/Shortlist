"""Training the two-tower model with in-batch sampled softmax and logQ correction.

Each training example is a user (their history up to some moment) and the
movie they liked next. A full softmax over every movie would score each user
against the whole catalogue per step. Instead each batch scores every user
against every target movie in the same batch: a user's own target is the
positive and the other users' targets are the negatives. That is cheap,
since the movie vectors are computed anyway, but the negatives are not
uniform: a movie shows up as someone's target in proportion to how popular
it is, so popular movies are pushed down far more often than rare ones.

The logQ correction (Yi et al., "Sampling-Bias-Corrected Neural Modeling for
Large Corpus Item Recommendations", RecSys 2019) undoes that: subtracting
log q_j, the log probability that movie j lands in a batch, from every logit
makes the sampled softmax an unbiased estimate of the full one. q comes from
counting how often each movie appears as a target, either up front or with
the paper's streaming estimator.

A movie that is the target of two users in one batch would otherwise be a
negative for each of them; those "accidental hits" are masked out.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from shortlist.retrieval.inputs import ItemInputs, UserInputs
from shortlist.retrieval.model import TwoTower


def in_batch_softmax_loss(
    user_vecs: torch.Tensor,
    item_vecs: torch.Tensor,
    item_ids: torch.Tensor,
    temperature: float,
    log_q: torch.Tensor | None = None,
    item_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean cross-entropy of each user's own item against the batch's other items.

    ``user_vecs`` and ``item_vecs`` are ``[batch, dim]``, row i of each being
    one example. ``item_ids`` names each row's item so repeats can be found.
    ``log_q`` is each row's item's log sampling probability; when given it is
    subtracted from that item's column of logits. ``item_bias`` is each row's
    item's learned bias, added to its column.
    """
    if user_vecs.shape != item_vecs.shape or item_ids.shape != user_vecs.shape[:1]:
        raise ValueError(
            f"shapes don't line up: users {tuple(user_vecs.shape)}, "
            f"items {tuple(item_vecs.shape)}, ids {tuple(item_ids.shape)}"
        )
    logits = user_vecs @ item_vecs.T / temperature  # [batch, batch]
    if item_bias is not None:
        logits = logits + item_bias.unsqueeze(0)
    if log_q is not None:
        logits = logits - log_q.unsqueeze(0)
    same = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    accidental = same & ~torch.eye(len(item_ids), dtype=torch.bool, device=same.device)
    logits = logits.masked_fill(accidental, float("-inf"))
    labels = torch.arange(len(item_ids), device=logits.device)
    return F.cross_entropy(logits, labels)


def log_q_from_counts(counts: torch.Tensor) -> torch.Tensor:
    """Log probability of each item being a batch target, from how often it is one.

    Items never seen get the smallest observed probability, so their
    correction is large but finite.
    """
    counts = counts.double()
    total = counts.sum()
    if total <= 0:
        raise ValueError("no counts")
    floor = counts[counts > 0].min()
    return (counts.clamp(min=floor) / total).log().float()


class StreamingFrequency:
    """The streaming frequency estimator from Yi et al. (2019), Algorithm 2.

    For each item it remembers the step it was last seen (``last``) and a
    moving average of the gap between sightings (``gap``). An item seen every
    ``g`` steps on average gets probability ``1 / g`` per step. It adapts as
    the training data drifts and needs no pass over the data up front. The
    paper hashes item ids into a fixed array; here items already have dense
    indices, so the arrays are indexed directly.
    """

    def __init__(self, num_items: int, alpha: float = 0.01) -> None:
        if num_items <= 0 or not 0 < alpha <= 1:
            raise ValueError(f"bad estimator settings: {num_items} items, alpha {alpha}")
        self.alpha = alpha
        self.step = 0
        self.last = torch.zeros(num_items + 1, dtype=torch.float64)
        self.gap = torch.full((num_items + 1,), float("nan"), dtype=torch.float64)

    def update(self, items: torch.Tensor) -> None:
        """Record one batch's items (each counted once per batch) and advance a step."""
        self.step += 1
        seen = items.unique()
        was = self.gap[seen]
        since = self.step - self.last[seen]
        first = was.isnan()
        # The first sighting has no previous one to measure from; start from
        # the gap since the beginning.
        self.gap[seen] = torch.where(first, since, (1 - self.alpha) * was + self.alpha * since)
        self.last[seen] = float(self.step)

    def log_q(self, items: torch.Tensor) -> torch.Tensor:
        """Estimated log probability that each item appears in a batch."""
        gap = self.gap[items]
        gap = torch.where(gap.isnan(), torch.full_like(gap, float(max(self.step, 1))), gap)
        return (1.0 / gap.clamp(min=1.0)).log().float()


@dataclass
class TrainingData:
    """Examples to train on: ``users`` row i liked catalogue row ``targets[i]`` next."""

    users: UserInputs
    targets: torch.Tensor  # [examples] rows of ``items``
    items: ItemInputs  # the whole catalogue

    def __post_init__(self) -> None:
        if len(self.users) != self.targets.numel():
            raise ValueError(f"{len(self.users)} users but {self.targets.numel()} targets")
        if self.targets.numel() and (
            self.targets.min() < 0 or self.targets.max() >= len(self.items)
        ):
            raise ValueError("a target is outside the catalogue")

    def __len__(self) -> int:
        return self.targets.numel()

    def target_counts(self) -> torch.Tensor:
        return torch.bincount(self.targets, minlength=len(self.items))


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 5
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 0.0
    # "counts": probabilities from target counts in the training data.
    # "streaming": the streaming estimator. "none": no correction.
    log_q: str = "counts"
    stream_alpha: float = 0.01
    clip_norm: float | None = 5.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size < 2 or self.lr <= 0:
            raise ValueError(f"bad training settings: {self}")
        if self.log_q not in ("counts", "streaming", "none"):
            raise ValueError(f"log_q must be counts, streaming or none, got {self.log_q!r}")


@dataclass
class TrainResult:
    losses: list[float] = field(default_factory=list)  # mean loss per epoch
    seconds: float = 0.0
    examples: int = 0


def train(
    model: TwoTower,
    data: TrainingData,
    config: TrainConfig = TrainConfig(),
    on_epoch: Callable[[int, float], None] | None = None,
) -> TrainResult:
    """Train ``model`` in place and return the loss after each epoch.

    Examples are shuffled each epoch with a generator seeded from the
    config, so a run repeats exactly. ``on_epoch(epoch, loss)`` is called
    after each epoch, for logging or evaluating on validation data.
    """
    if len(data) < 2:
        raise ValueError("need at least two examples to have in-batch negatives")
    gen = torch.Generator().manual_seed(config.seed)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    static_log_q = log_q_from_counts(data.target_counts()) if config.log_q == "counts" else None
    stream = (
        StreamingFrequency(len(data.items), config.stream_alpha)
        if config.log_q == "streaming"
        else None
    )
    result = TrainResult()
    start = time.perf_counter()
    model.train()
    for epoch in range(config.epochs):
        order = torch.randperm(len(data), generator=gen)
        total, batches = 0.0, 0
        for b in range(0, len(order), config.batch_size):
            rows = order[b : b + config.batch_size]
            if rows.numel() < 2:
                continue  # one example has no negatives
            targets = data.targets[rows]
            if stream is not None:
                stream.update(targets)
                log_q = stream.log_q(targets)
            elif static_log_q is not None:
                log_q = static_log_q[targets]
            else:
                log_q = None
            user_vecs = model.users(data.users.select(rows))
            batch_items = model.drop_ids(data.items.select(targets), gen)
            item_vecs = model.items(batch_items)
            bias = model.item_bias(batch_items) if model.bias is not None else None
            loss = in_batch_softmax_loss(
                user_vecs, item_vecs, targets, model.cfg.temperature, log_q, bias
            )
            opt.zero_grad()
            loss.backward()
            if config.clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            opt.step()
            total += loss.item()
            batches += 1
            result.examples += rows.numel()
        mean = total / max(batches, 1)
        if not math.isfinite(mean):
            raise FloatingPointError(f"loss became {mean} in epoch {epoch}")
        result.losses.append(mean)
        if on_epoch is not None:
            on_epoch(epoch, mean)
    result.seconds = time.perf_counter() - start
    model.eval()
    return result
