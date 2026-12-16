import polars as pl
import pytest

from shortlist.data.load import (
    clean_ratings,
    load_movielens,
    positives,
    read_movies,
    read_ratings,
)
from shortlist.data.synthetic import SyntheticSpec, main, write_synthetic


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("ml")
    planted = write_synthetic(d, SyntheticSpec(users=80, movies=120, seed=3))
    return d, planted


def write(path, text):
    path.write_text(text)
    return path


def test_movies_parse_year_title_and_genres(tmp_path):
    p = write(
        tmp_path / "movies.csv",
        "movieId,title,genres\n"
        "1,Toy Story (1995),Adventure|Animation|Children\n"
        '2,"American President, The (1995)",Comedy|Drama|Romance\n'
        "3,Babylon 5,Sci-Fi\n"
        "4,Fawlty Towers (1975-1979) ,Comedy\n"
        "5,Unknown Film (2015),(no genres listed)\n",
    )
    m = read_movies(p)
    assert m["title"].to_list() == [
        "Toy Story",
        "American President, The",
        "Babylon 5",
        "Fawlty Towers",
        "Unknown Film",
    ]
    assert m["year"].to_list() == [1995, 1995, None, 1975, 2015]
    assert m["genres"].to_list()[0] == ["Adventure", "Animation", "Children"]
    assert m["genres"].to_list()[4] == []


def test_ratings_get_types_and_utc_time(tmp_path):
    p = write(tmp_path / "ratings.csv", "userId,movieId,rating,timestamp\n1,17,4.0,944249077\n")
    r = read_ratings(p)
    assert r.schema["userId"] == pl.Int32
    assert r.schema["rating"] == pl.Float32
    assert str(r["ts"][0]) == "1999-12-03 19:24:37+00:00"


def test_clean_ratings_rules():
    raw = pl.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 3, 3],
            "movieId": [10, 10, 11, 10, 99, 10, 11],
            "rating": [2.0, 4.5, 3.25, 6.0, 4.0, 0.5, 5.0],
            "ts": [100, 200, 300, 400, 500, 600, 600],
        },
        schema_overrides={"rating": pl.Float32},
    ).with_columns(pl.from_epoch("ts", time_unit="s"))
    cleaned, dropped = clean_ratings(raw, pl.Series([10, 11]))
    assert dropped == {
        "ratings_off_scale": 2,  # 3.25 is not a half star, 6.0 is above 5
        "ratings_unknown_movie": 1,  # movie 99
        "ratings_duplicate": 1,  # user 1 rated movie 10 twice
    }
    pairs = {(u, m): r for u, m, r in cleaned.select("userId", "movieId", "rating").iter_rows()}
    assert pairs == {(1, 10): 4.5, (3, 10): 0.5, (3, 11): 5.0}  # the later 4.5 wins
    assert cleaned["ts"].is_sorted()


def test_duplicate_with_same_time_keeps_last_row_in_file():
    raw = pl.DataFrame(
        {"userId": [1, 1], "movieId": [5, 5], "rating": [2.0, 4.0], "ts": [7, 7]},
        schema_overrides={"rating": pl.Float32},
    ).with_columns(pl.from_epoch("ts", time_unit="s"))
    cleaned, _ = clean_ratings(raw, pl.Series([5]))
    assert cleaned["rating"].to_list() == [4.0]


def test_positive_threshold():
    r = pl.DataFrame(
        {"userId": [1, 1, 1], "movieId": [1, 2, 3], "rating": [3.5, 4.0, 5.0], "ts": [1, 2, 3]}
    )
    assert positives(r)["movieId"].to_list() == [2, 3]
    assert positives(r, threshold=4.5)["movieId"].to_list() == [3]
    assert positives(r).columns == ["userId", "movieId", "ts"]


def test_synthetic_dataset_cleans_exactly_the_planted_rows(synth):
    d, planted = synth
    ml = load_movielens(d)
    assert ml.dropped["ratings_off_scale"] == planted.off_scale_ratings
    assert ml.dropped["ratings_unknown_movie"] == planted.unknown_movie_ratings
    assert ml.dropped["ratings_duplicate"] == planted.duplicate_pairs
    assert ml.dropped["tags_dropped"] >= 1  # the empty tag
    assert ml.ratings.select("userId", "movieId").is_duplicated().sum() == 0
    assert ml.ratings["rating"].is_between(0.5, 5.0).all()
    assert set(ml.ratings["movieId"].unique()) <= set(ml.movies["movieId"])


def test_synthetic_tags_are_normalised(synth):
    d, _ = synth
    tags = load_movielens(d).tags
    assert tags.height > 0
    assert (tags["tag"] == tags["tag"].str.strip_chars().str.to_lowercase()).all()
    assert "" not in tags["tag"].to_list()


def test_synthetic_summary_and_signal(synth):
    d, _ = synth
    ml = load_movielens(d)
    s = ml.summary()
    assert s["users"] == 80
    assert s["movies"] == 120
    assert 0 < s["positives"] < s["ratings"]
    # Users lean towards a favourite genre, so positives are common but not universal.
    share = s["positives"] / s["ratings"]
    assert 0.2 < share < 0.8


def test_synthetic_is_deterministic(tmp_path):
    write_synthetic(tmp_path / "a", SyntheticSpec(users=20, movies=40, seed=9))
    write_synthetic(tmp_path / "b", SyntheticSpec(users=20, movies=40, seed=9))
    for name in ("movies.csv", "ratings.csv", "tags.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_tags_file_is_optional(synth, tmp_path):
    d, _ = synth
    for name in ("movies.csv", "ratings.csv"):
        (tmp_path / name).write_bytes((d / name).read_bytes())
    ml = load_movielens(tmp_path)
    assert ml.tags.height == 0
    assert ml.tags.columns == ["userId", "movieId", "tag", "ts"]


def test_synthetic_cli(tmp_path, capsys):
    main(["--out", str(tmp_path / "s"), "--users", "10", "--movies", "20"])
    assert (tmp_path / "s" / "ratings.csv").exists()
    assert "wrote" in capsys.readouterr().out
