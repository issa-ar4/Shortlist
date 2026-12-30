"""The DCN-v2 ranker: cross layers, feature scaling, training and early stopping."""

import numpy as np
import polars as pl
import pytest
import torch
from test_lambdarank import synthetic_pairs

from shortlist.ranking import (
    CrossLayer,
    DCNConfig,
    DCNRanker,
    DCNv2,
    FeatureScaler,
    ndcg_at_k,
    split_users,
)

FAST = DCNConfig(epochs=12, patience=3, deep_layers=(32,), users_per_batch=32)


def test_cross_layer_by_hand():
    layer = CrossLayer(3)
    with torch.no_grad():
        layer.w.weight.copy_(torch.eye(3))
        layer.w.bias.zero_()
    x0 = torch.tensor([[1.0, 2.0, 3.0]])
    x = torch.tensor([[4.0, 5.0, 6.0]])
    # x0 * (I x + 0) + x
    assert torch.equal(layer(x0, x), torch.tensor([[8.0, 15.0, 24.0]]))
    low = CrossLayer(100, rank=8)
    full = CrossLayer(100)
    assert sum(p.numel() for p in low.parameters()) < sum(p.numel() for p in full.parameters()) / 5
    assert low(torch.ones(2, 100), torch.ones(2, 100)).shape == (2, 100)


def test_network_shapes_both_structures():
    for structure in ("stacked", "parallel"):
        net = DCNv2(7, DCNConfig(structure=structure, cross_layers=2, deep_layers=(16, 8)))
        assert net(torch.randn(5, 7)).shape == (5,)
        assert net(torch.randn(3, 4, 7)).shape == (3, 4)
    with pytest.raises(ValueError):
        DCNConfig(structure="sideways")
    with pytest.raises(ValueError):
        DCNConfig(loss="hinge")


def test_scaler_standardises_and_flags_missing_values():
    train = pl.DataFrame({"a": [1.0, 3.0, None, 5.0], "b": [2.0, 2.0, 2.0, 2.0]})
    sc = FeatureScaler(["a", "b"]).fit(train)
    assert (
        sc.mean[0] == pytest.approx(3.0) and sc.std[1] == 1.0
    )  # constant column: no division by 0
    assert sc.width == 3  # a, b and a's missing flag
    got = sc.transform(pl.DataFrame({"a": [3.0, None, 9.0], "b": [2.0, 2.0, 4.0]}))
    sd = np.std([1.0, 3.0, 5.0])
    np.testing.assert_allclose(got[:, 0], [0.0, 0.0, 6.0 / sd], rtol=1e-6)
    np.testing.assert_allclose(got[:, 1], [0.0, 0.0, 2.0])
    np.testing.assert_array_equal(got[:, 2], [0.0, 1.0, 0.0])


def test_dcn_learns_the_signal_and_keeps_its_best_epoch():
    pairs = synthetic_pairs(600, seed=0)
    train, stop, held = split_users(pairs)
    ranker = DCNRanker(FAST).fit(train, stop)
    held = ranker.score(held)
    learned = ndcg_at_k(held, "dcn")
    assert learned > ndcg_at_k(held, "retrieval_score") > ndcg_at_k(held, pl.col("movieId").hash(7))
    assert learned > 0.95 * ndcg_at_k(held, "genre_affinity_mean")
    # The weights kept are the best epoch's, so scoring the early-stopping
    # users again gives exactly that epoch's NDCG.
    best = max(ranker.history, key=lambda e: e.ndcg)
    assert ranker.best_epoch == best.epoch
    assert ndcg_at_k(ranker.score(stop), "dcn") == pytest.approx(best.ndcg)
    assert 1 <= len(ranker.history) <= FAST.epochs
    # Scores come back in the order given.
    shuffled = held.sample(fraction=1.0, shuffle=True, seed=3)
    np.testing.assert_allclose(
        ranker.score(shuffled).sort("userId", "movieId")["dcn"],
        held.sort("userId", "movieId")["dcn"],
        rtol=1e-5,
    )


def test_cross_layers_find_an_interaction_a_linear_model_cannot():
    """Liked when two features have the same sign: a product, invisible to
    any weighted sum of the features. Cross layers with no MLP learn it."""
    rng = np.random.default_rng(1)
    users, per = 500, 30
    a, b = rng.normal(size=users * per), rng.normal(size=users * per)
    label = ((a * b > 0.3) & (rng.uniform(size=a.size) < 0.6)).astype(np.int64)
    pairs = pl.DataFrame(
        {
            "userId": np.repeat(np.arange(users), per),
            "movieId": np.tile(np.arange(per), users),
            "a": a,
            "b": b,
            "label": label,
        }
    )
    train, stop, held = split_users(pairs)
    common = {"deep_layers": (), "epochs": 25, "patience": 6, "lr": 1e-2, "users_per_batch": 16}
    linear = DCNConfig(cross_layers=0, **common)
    cross = DCNConfig(cross_layers=2, **common)
    lin = ndcg_at_k(DCNRanker(linear, ["a", "b"]).fit(train, stop).score(held), "dcn")
    crs = ndcg_at_k(DCNRanker(cross, ["a", "b"]).fit(train, stop).score(held), "dcn")
    assert crs > lin + 0.15, (lin, crs)


def test_same_seed_same_model():
    pairs = synthetic_pairs(200, seed=1)
    train, stop, held = split_users(pairs)
    cfg = DCNConfig(epochs=3, patience=3, deep_layers=(16,), seed=4)
    a = DCNRanker(cfg).fit(train, stop).predict(held)
    b = DCNRanker(cfg).fit(train, stop).predict(held)
    np.testing.assert_array_equal(a, b)


def test_pointwise_loss_and_parallel_structure_train_too():
    pairs = synthetic_pairs(300, seed=2)
    train, stop, held = split_users(pairs)
    for cfg in (
        DCNConfig(loss="pointwise", epochs=4, patience=4, deep_layers=(16,)),
        DCNConfig(structure="parallel", low_rank=4, epochs=4, patience=4, deep_layers=(16,)),
    ):
        ranker = DCNRanker(cfg).fit(train, stop)
        assert ndcg_at_k(ranker.score(held), "dcn") > ndcg_at_k(held, "retrieval_score")


def test_refuses_without_likes_or_fitting():
    with pytest.raises(RuntimeError):
        DCNRanker().predict(synthetic_pairs(2, 0))
    pairs = synthetic_pairs(30, seed=3).with_columns(label=pl.lit(0, pl.Int64))
    with pytest.raises(ValueError):
        DCNRanker(FAST).fit(pairs, pairs)


def test_training_script_runs(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "bench" / "train_dcn.py"
    spec = importlib.util.spec_from_file_location("train_dcn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pairs = synthetic_pairs(300, seed=4).with_columns(
        retrieval_rank=pl.int_range(pl.len()).over("userId")
    )
    pairs.write_parquet(tmp_path / "pairs.parquet")
    results = tmp_path / "RESULTS.md"
    out = module.main(
        [
            "--pairs",
            str(tmp_path / "pairs.parquet"),
            "--epochs",
            "2",
            "--record",
            "Smoke",
            "--results",
            str(results),
        ]
    )
    assert "| DCN-v2 |" in out and "| retrieval order |" in out
    assert "## Smoke" in results.read_text()
