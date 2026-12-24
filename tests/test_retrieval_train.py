import math
import random

import pytest
import torch
import torch.nn.functional as F

from shortlist.retrieval import (
    ItemInputs,
    StreamingFrequency,
    TowerConfig,
    TrainConfig,
    TrainingData,
    TwoTower,
    UserInputs,
    Vocab,
    in_batch_softmax_loss,
    train,
)
from shortlist.retrieval.train import log_q_from_counts

SMALL = TowerConfig(dim=16, id_dim=16, feature_dim=4, hidden=32, history_len=4)


def test_loss_by_hand_with_correction_and_an_accidental_hit():
    users = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    items = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    ids = torch.tensor([7, 8, 7])  # rows 0 and 2 have the same item
    log_q = torch.tensor([math.log(0.5), math.log(0.25), math.log(0.5)])
    t = 0.5
    got = in_batch_softmax_loss(users, items, ids, t, log_q)

    logits = users @ items.T / t - log_q
    want = 0.0
    for i in range(3):
        keep = [j for j in range(3) if j == i or ids[j] != ids[i]]
        row = logits[i, keep]
        want += -(logits[i, i] - torch.logsumexp(row, 0))
    torch.testing.assert_close(got, want / 3)


def test_without_correction_it_is_plain_softmax():
    users = torch.eye(3)
    items = torch.eye(3)
    ids = torch.arange(3)
    plain = in_batch_softmax_loss(users, items, ids, 1.0)
    torch.testing.assert_close(plain, F.cross_entropy(users @ items.T, torch.arange(3)))
    # The same log q for every item shifts every logit equally: no change.
    same = in_batch_softmax_loss(users, items, ids, 1.0, torch.full((3,), -1.0))
    torch.testing.assert_close(same, plain)


def test_loss_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        in_batch_softmax_loss(torch.zeros(3, 2), torch.zeros(2, 2), torch.arange(3), 1.0)


def test_log_q_from_counts():
    got = log_q_from_counts(torch.tensor([0, 1, 3]))
    torch.testing.assert_close(got.exp(), torch.tensor([0.25, 0.25, 0.75]))
    with pytest.raises(ValueError):
        log_q_from_counts(torch.zeros(3))


def test_streaming_estimator_learns_each_items_rate():
    est = StreamingFrequency(3, alpha=0.05)
    for step in range(1, 2001):
        seen = [1]  # every step
        if step % 2 == 0:
            seen.append(2)
        if step % 5 == 0:
            seen.append(3)
        est.update(torch.tensor(seen + seen))  # repeats in a batch count once
    probs = est.log_q(torch.tensor([1, 2, 3])).exp()
    torch.testing.assert_close(probs, torch.tensor([1.0, 0.5, 0.2]), atol=0.01, rtol=0)
    # Never seen: one sighting over the whole run.
    assert est.log_q(torch.tensor([0])).exp().item() == pytest.approx(1 / 2000)


def planted(n: int = 1600, popular_share: float = 0.0, seed: int = 0):
    """Four groups of ten movies. Users have liked three of their group's
    movies and like another of the group next; with popular_share, that
    share of users like movie 1 next instead, whatever their group."""
    rng = random.Random(seed)
    vocab = Vocab(movie_ids=tuple(range(1, 41)), genres=("A",), tags=("t",))
    histories, targets = [], []
    for _ in range(n):
        g = rng.randrange(4)
        # Movie 1 belongs to no group.
        group = list(range(max(2, 1 + g * 10), 11 + g * 10))
        h = rng.sample(group, 3)
        histories.append(h)
        nxt = 1 if rng.random() < popular_share else rng.choice([m for m in group if m not in h])
        targets.append(vocab.movie(nxt) - 1)
    zeros = torch.zeros(40, 1, dtype=torch.long)
    items = ItemInputs(torch.arange(1, 41), zeros, zeros, torch.zeros(40, dtype=torch.long))
    users = UserInputs.from_histories(histories, vocab, SMALL.history_len)
    return vocab, TrainingData(users, torch.tensor(targets), items)


def test_training_learns_planted_groups():
    vocab, data = planted()
    model = TwoTower(vocab, SMALL)
    result = train(model, data, TrainConfig(epochs=10, batch_size=64, lr=0.01))
    assert len(result.losses) == 10 and result.losses[-1] < result.losses[0] * 0.8
    assert result.examples == 10 * len(data) and result.seconds > 0
    with torch.no_grad():
        scores = model(data.users, data.items)
    top10 = scores.topk(10, dim=1).indices
    hits = (top10 == data.targets.unsqueeze(1)).any(1).float().mean().item()
    assert hits > 0.6, f"target in the top 10 for {hits:.0%} of examples; a random guess gets 25%"
    assert not model.training


def test_log_q_correction_stops_popular_items_being_pushed_down():
    # Movie 1 is next for 40% of users. As an in-batch negative it shows up
    # in nearly every batch, so without the correction it is penalised far
    # more than the softmax over all movies would, and ends up ranked below
    # niche movies. With it, the model ranks it first, as the data says.
    def mean_rank_of_popular(log_q: str) -> float:
        vocab, data = planted(popular_share=0.4)
        model = TwoTower(vocab, SMALL)
        train(model, data, TrainConfig(epochs=15, batch_size=64, lr=0.01, log_q=log_q))
        with torch.no_grad():
            scores = model(data.users, data.items)
        return (scores > scores[:, :1]).sum(1).float().mean().item()

    without, with_counts = mean_rank_of_popular("none"), mean_rank_of_popular("counts")
    assert with_counts < 0.5 and without > 2.0, (without, with_counts)


def test_same_seed_same_run():
    vocab, data = planted(400)
    runs = []
    for _ in range(2):
        model = TwoTower(vocab, SMALL)
        runs.append(train(model, data, TrainConfig(epochs=2, batch_size=32, log_q="streaming")))
    assert runs[0].losses == runs[1].losses


def test_epoch_callback_and_bad_inputs():
    vocab, data = planted(100)
    seen = []
    train(
        TwoTower(vocab, SMALL),
        data,
        TrainConfig(epochs=2, batch_size=32),
        on_epoch=lambda e, loss: seen.append((e, loss)),
    )
    assert [e for e, _ in seen] == [0, 1]
    with pytest.raises(ValueError):
        TrainingData(data.users, data.targets[:5], data.items)
    with pytest.raises(ValueError):
        TrainingData(data.users, torch.full((len(data),), 40), data.items)
    with pytest.raises(ValueError):
        TrainConfig(log_q="sometimes")
    with pytest.raises(ValueError):
        TrainConfig(batch_size=1)
