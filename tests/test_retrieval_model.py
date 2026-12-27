import pytest
import torch
import torch.nn.functional as F

from shortlist.data.features import features_from_splits
from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.retrieval import ItemInputs, TowerConfig, TwoTower, UserInputs, Vocab
from shortlist.retrieval.inputs import YEAR_BUCKETS, year_bucket

CFG = TowerConfig(dim=16, id_dim=16, feature_dim=8, hidden=32, history_len=6, heads=2)


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    write_synthetic(d, SyntheticSpec(users=80, movies=60))
    ml = load_movielens(d)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings)
    splits = split_by_time(ml.ratings, SplitConfig(val_start, test_start))
    return features_from_splits(splits, ml.movies, ml.tags)


@pytest.fixture(scope="module")
def vocab(tables):
    return Vocab.from_tables(tables)


def model(vocab: Vocab, **changes) -> TwoTower:
    cfg = TowerConfig(**{**CFG.__dict__, **changes})
    return TwoTower(vocab, cfg)


def tiny_vocab(movies: int = 10) -> Vocab:
    return Vocab(movie_ids=tuple(range(100, 100 + movies)), genres=("A", "B"), tags=("t",))


def test_year_buckets():
    assert year_bucket(None) == 0
    assert year_bucket(1900) == 1 and year_bucket(1904) == 1 and year_bucket(1905) == 2
    assert year_bucket(1850) == 1
    assert year_bucket(2100) == YEAR_BUCKETS


def test_item_inputs_from_features(tables, vocab):
    items = ItemInputs.from_table(tables.items, vocab)
    assert len(items) == tables.items.height == vocab.num_movies
    assert items.movie.tolist() == list(range(1, vocab.num_movies + 1))
    # Each row lists its genre ids then padding; a movie with "(no genres listed)" has none.
    for row, genres in zip(items.genres.tolist(), tables.items["genres"].to_list(), strict=True):
        assert row[: len(genres)] == [vocab.genre(g) for g in genres]
        assert all(g == 0 for g in row[len(genres) :])
    assert vocab.movie(-5) == 0 and vocab.genre("Western") == 0


def test_user_inputs_are_right_aligned_and_truncated():
    v = tiny_vocab()
    users = UserInputs.from_histories([[100, 101], [], [100, 101, 102, 103, 104]], v, 3)
    assert users.history.tolist() == [[0, 1, 2], [0, 0, 0], [3, 4, 5]]
    assert users.dense.shape == (3, UserInputs.DENSE)
    assert users.dense[1].tolist() == [0.0, 0.0, 0.0]
    full = UserInputs.from_histories(
        [[100]], v, 3, n_ratings=[9], n_positives=[4], mean_rating=[4.0]
    )
    torch.testing.assert_close(full.dense[0], torch.tensor([2.302585, 1.609438, 0.5]))


def test_towers_give_unit_vectors(tables, vocab):
    m = model(vocab)
    items = ItemInputs.from_table(tables.items, vocab)
    users = UserInputs.from_table(tables.users, vocab, CFG.history_len)
    iv, uv = m.items(items), m.users(users)
    assert iv.shape == (len(items), CFG.dim) and uv.shape == (len(users), CFG.dim)
    torch.testing.assert_close(iv.norm(dim=-1), torch.ones(len(items)))
    torch.testing.assert_close(uv.norm(dim=-1), torch.ones(len(users)))
    scores = m(users, items)
    assert scores.shape == (len(users), len(items))
    assert scores.abs().max() <= 1 / CFG.temperature + 1e-4


def test_attention_ignores_padding_and_handles_empty_history():
    v = tiny_vocab()
    m = model(v, history_len=5)
    users = UserInputs.from_histories([[100, 105], []], v, 5)
    m.users(users)
    w = m.users.pool.weights  # [users, heads, 1 + history_len]; slot 0 is "no history"
    torch.testing.assert_close(w.sum(-1), torch.ones(2, CFG.heads))
    assert (w[0, :, 1:4] == 0).all(), "padding got attention"
    assert (w[0, :, 4:] > 0).all()
    assert (w[1, :, 0] == 1).all() and (w[1, :, 1:] == 0).all()


def test_padding_width_does_not_matter_but_order_does():
    v = tiny_vocab()
    m = model(v, history_len=8).eval()
    short = UserInputs.from_histories([[100, 101, 102]], v, 8)
    padded = UserInputs(
        torch.tensor([[0, 0, 0, 0, 0, 1, 2, 3]]), short.dense
    )  # the same thing written out by hand
    torch.testing.assert_close(m.users(short), m.users(padded))
    reordered = UserInputs.from_histories([[102, 101, 100]], v, 8)
    assert not torch.allclose(m.users(short), m.users(reordered)), "recency had no effect"


def test_one_shared_movie_embedding(vocab):
    m = model(vocab)
    assert m.items.movie_embedding is m.users.movie_embedding is m.movie_embedding
    assert m.movie_embedding.weight[0].abs().sum() == 0
    names = [n for n, _ in m.named_parameters()]
    assert len(names) == len(set(names))
    assert sum(1 for n in names if "movie_embedding" in n) == 1


def test_every_part_gets_gradient(tables, vocab):
    m = model(vocab)
    items = ItemInputs.from_table(tables.items, vocab)
    users = UserInputs.from_table(tables.users, vocab, CFG.history_len)
    rows = torch.arange(len(users)) % len(items)
    loss = F.cross_entropy(m(users, items), rows)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"{name} got no gradient"
    assert m.movie_embedding.weight.grad[0].abs().sum() == 0, "padding row was trained"


def test_model_can_fit_a_planted_pattern():
    # Users who liked movie 100 next like 101; users who liked 102 next like 103.
    v = tiny_vocab(4)
    users = UserInputs.from_histories([[100], [102]] * 8, v, 4)
    targets = torch.tensor([1, 3] * 8)  # rows of the item table below
    items = ItemInputs(
        movie=torch.arange(1, 5),
        genres=torch.zeros(4, 1, dtype=torch.long),
        tags=torch.zeros(4, 1, dtype=torch.long),
        year=torch.zeros(4, dtype=torch.long),
    )
    m = model(v, history_len=4)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = F.cross_entropy(m(users, items), targets)
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
    assert loss.item() < first / 4
    assert (m(users, items).argmax(-1) == targets).all()


def test_encode_items_batches_and_keeps_mode(tables, vocab):
    m = model(vocab).train()
    items = ItemInputs.from_table(tables.items, vocab)
    a, b = m.encode_items(items, batch=7), m.encode_items(items, batch=1000)
    torch.testing.assert_close(a, b)
    assert m.training and not a.requires_grad


@pytest.mark.parametrize(
    "changes", [{"id_dim": 15}, {"dim": 0}, {"temperature": 0.0}, {"history_len": -1}]
)
def test_bad_config_is_refused(changes):
    with pytest.raises(ValueError):
        TowerConfig(**{**CFG.__dict__, **changes})


def test_item_bias_adds_to_scores_and_survives_an_inner_product_search(tables, vocab):
    m = model(vocab, item_bias=True)
    assert model(vocab).bias is None
    items = ItemInputs.from_table(tables.items, vocab)
    users = UserInputs.from_table(tables.users, vocab, CFG.history_len)
    with torch.no_grad():
        m.bias.weight.normal_()
        m.bias.weight[0].zero_()
        u, v, b = m.users(users), m.items(items), m.item_bias(items)
        plain = u @ v.T / CFG.temperature
        torch.testing.assert_close(m(users, items), plain + b)
        # Appending the bias to each movie and a 1 to each user keeps the same scores.
        keyed = m.search_queries(u) @ m.search_keys(v, b).T
        torch.testing.assert_close(keyed, plain + b)
    loss = F.cross_entropy(m(users, items), torch.arange(len(users)) % len(items))
    loss.backward()
    assert m.bias.weight.grad.abs().sum() > 0 and m.bias.weight.grad[0].abs().sum() == 0
