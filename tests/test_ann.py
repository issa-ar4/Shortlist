"""FAISS indexes over the item vectors, and how much recall they give up."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from shortlist.data.load import load_movielens
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.retrieval import (
    IndexConfig,
    ItemIndex,
    TowerConfig,
    TrainConfig,
    TwoTowerRecommender,
    overlap_at_k,
)


def unit(n: int, dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, dim, generator=g), dim=-1)


ITEMS = unit(4000, 16, 0)
QUERIES = unit(200, 16, 1)
IDS = list(range(10_000, 14_000))


def exact_rows(k: int) -> np.ndarray:
    return torch.topk(QUERIES @ ITEMS.T, k).indices.numpy()


def test_overlap_by_hand():
    exact = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    approx = np.array([[4, 3, 9, 1], [5, -1, -1, -1]])
    assert overlap_at_k(approx, exact, 4) == pytest.approx((3 + 1) / 8)
    assert overlap_at_k(exact, exact, 2) == 1.0
    with pytest.raises(ValueError):
        overlap_at_k(approx, exact, 5)


def test_flat_index_is_exact_and_answers_with_movie_ids():
    index = ItemIndex.build(ITEMS, IDS, IndexConfig("flat"))
    rows, scores = index.search(QUERIES, 50)
    # Not quite 1.0: two movies can tie to within float32 rounding at the cutoff.
    assert overlap_at_k(rows, exact_rows(50), 50) > 0.999
    torch.testing.assert_close(
        torch.from_numpy(scores), torch.topk(QUERIES @ ITEMS.T, 50).values, atol=1e-5, rtol=0
    )
    ids = index.search_ids(QUERIES[:2], 5)
    assert ids[0] == [IDS[r] for r in rows[0, :5]]


def test_more_search_effort_loses_less():
    exact = exact_rows(100)
    hnsw = [
        overlap_at_k(
            ItemIndex.build(ITEMS, IDS, IndexConfig("hnsw", ef_search=ef)).search(QUERIES, 100)[0],
            exact,
            100,
        )
        for ef in (16, 64, 400)
    ]
    assert hnsw[0] < hnsw[1] < hnsw[2] and hnsw[2] > 0.97
    ivf = [
        overlap_at_k(
            ItemIndex.build(ITEMS, IDS, IndexConfig("ivf", nlist=64, nprobe=p)).search(
                QUERIES, 100
            )[0],
            exact,
            100,
        )
        for p in (1, 8, 64)
    ]
    assert ivf[0] < ivf[1] < ivf[2]
    assert ivf[2] == 1.0  # probing every cell is an exhaustive search


def test_save_and_load_keep_results_and_settings(tmp_path):
    for cfg in (IndexConfig("hnsw", ef_search=40), IndexConfig("ivf", nlist=32, nprobe=4)):
        index = ItemIndex.build(ITEMS, IDS, cfg)
        index.save(tmp_path / cfg.kind)
        back = ItemIndex.load(tmp_path / cfg.kind)
        assert back.config == cfg and back.movie_ids == IDS
        assert np.array_equal(back.search(QUERIES, 30)[0], index.search(QUERIES, 30)[0])


def test_bad_inputs():
    with pytest.raises(ValueError):
        IndexConfig("annoy")
    with pytest.raises(ValueError):
        IndexConfig("hnsw", ef_search=0)
    with pytest.raises(ValueError):
        ItemIndex.build(ITEMS, IDS[:10], IndexConfig("flat"))
    small = ItemIndex.build(ITEMS[:5], IDS[:5], IndexConfig("flat"))
    assert small.search(QUERIES[:1], 50)[0].shape == (1, 5)  # k capped at the catalogue


@pytest.fixture(scope="module")
def ml(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    write_synthetic(out, SyntheticSpec(users=150, movies=200))
    return load_movielens(out)


def test_recommender_through_an_index(ml):
    rec = TwoTowerRecommender(
        ml.movies,
        ml.tags,
        TowerConfig(dim=16, id_dim=16, feature_dim=4, hidden=32, history_len=10),
        TrainConfig(epochs=2, batch_size=128),
    ).fit(ml.ratings)
    users = sorted(set(ml.ratings["userId"].to_list()))[:30] + [999_999]
    exact = rec.recommend(users, 20)
    rec.build_index(IndexConfig("flat"))
    assert rec.recommend(users, 20) == exact
    rec.build_index(IndexConfig("hnsw", ef_search=400))
    got = rec.recommend(users, 20)
    for u in users:
        assert len(got[u]) == 20 and not set(got[u]) & rec.seen.get(u, set())
    same = sum(len(set(got[u]) & set(exact[u])) for u in users) / (20 * len(users))
    assert same > 0.95


def test_recommender_with_item_bias_through_an_index(ml):
    rec = TwoTowerRecommender(
        ml.movies,
        ml.tags,
        TowerConfig(dim=16, id_dim=16, feature_dim=4, hidden=32, history_len=10, item_bias=True),
        TrainConfig(epochs=2, batch_size=128),
    ).fit(ml.ratings)
    assert rec.item_bias.abs().sum() > 0  # training moved the biases
    users = sorted(set(ml.ratings["userId"].to_list()))[:30] + [999_999]
    exact = rec.recommend(users, 20)
    rec.build_index(IndexConfig("flat"))
    assert rec.recommend(users, 20) == exact


def test_bench_script_runs(tmp_path):
    path = Path(__file__).parents[1] / "bench" / "run_ann.py"
    spec = importlib.util.spec_from_file_location("run_ann", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = tmp_path / "RESULTS.md"
    results.write_text("# Results\n")
    args = ["--synthetic", "--users", "120", "--movies", "600", "--tt-epochs", "1"]
    out = module.main([*args, "--record", "Smoke", "--results", str(results)])
    assert "| flat (exact) | 1.0000 | 1.0000 |" in out
    assert "## Smoke" in results.read_text()


def load_bench(name: str):
    path = Path(__file__).parents[1] / "bench" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_latency_bench_runs_on_generated_and_saved_vectors(tmp_path):
    latency = load_bench("run_latency")
    results = tmp_path / "RESULTS.md"
    results.write_text("# Results\n")
    out = latency.main(
        ["--items", "3000", "--queries", "40", "--record", "Smoke", "--results", str(results)]
    )
    assert "| exact, torch matmul + topk |" in out and "| hnsw ef_search=256 |" in out
    assert "User tower, one user" in out and "## Smoke" in results.read_text()
    # Vectors saved by run_ann.py work too.
    vecs = tmp_path / "v.npz"
    np.savez(vecs, items=ITEMS.numpy(), users=QUERIES.numpy())
    out = latency.main(["--vectors", str(vecs), "--queries", "50", "--k", "20"])
    assert "4,000 item vectors" in out and "50 queries" in out


def test_run_ann_saves_vectors(tmp_path):
    ann = load_bench("run_ann")
    path = tmp_path / "vectors.npz"
    args = ["--synthetic", "--users", "120", "--movies", "600", "--tt-epochs", "1"]
    ann.main([*args, "--save-vectors", str(path)])
    data = np.load(path)
    assert data["items"].shape[0] == 600 and data["users"].shape[1] == data["items"].shape[1]
