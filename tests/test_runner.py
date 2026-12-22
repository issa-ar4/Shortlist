import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pytest

from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.runner import RunConfig, append_results, build_model, markdown, run

SMALL = RunConfig(als_factors=8, als_iterations=3, neighbors=20)


def load_bench_script():
    path = Path(__file__).parents[1] / "bench" / "run_baselines.py"
    spec = importlib.util.spec_from_file_location("run_baselines", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    data = tmp_path_factory.mktemp("synthetic")
    write_synthetic(data, SyntheticSpec(users=150, movies=120))
    return run(data, SMALL, log=lambda _: None)


def test_every_model_is_scored_on_validation_and_test(result):
    for scored in (result.validation, result.test):
        assert [r.name for r in scored] == ["popular", "cooccurrence", "als"]
        for r in scored:
            assert r.fit_seconds >= 0 and r.eval_seconds >= 0
            assert r.report.ks == (10, 100)
            assert 0.0 <= r.report.get("recall", 10) <= r.report.get("recall", 100) <= 1.0


def test_cutoffs_and_split_sizes_are_recorded(result):
    val_start, test_start = result.cutoffs
    assert val_start < test_start
    s = result.split_summary
    assert s["train"] > s["val"] > 0 and s["test"] > 0
    assert result.data_summary["ratings"] == s["train"] + s["val"] + s["test"] + s["cold_start"]


def test_learned_baselines_beat_popularity_on_planted_tastes(result):
    # Synthetic users each favour one genre, so anything that looks at a
    # user's history should do better than the same list for everyone.
    by_name = {r.name: r.report.get("recall", 10) for r in result.test}
    assert by_name["cooccurrence"] > by_name["popular"]
    assert by_name["als"] > by_name["popular"]


def test_markdown_holds_the_run_details(result):
    when = datetime(2026, 12, 22, 1, 2, tzinfo=UTC)
    text = markdown(result, "Synthetic check", "python bench/run_baselines.py --synthetic", when)
    assert text.startswith("## Synthetic check\n")
    assert "- Date: 2026-12-22 01:02 UTC" in text
    assert "`python bench/run_baselines.py --synthetic`" in text
    assert "- Machine: os " in text
    assert text.count("| popular |") == 2  # once for test, once for validation
    test_rows = text.split("Validation set")[0]
    pop = result.test[0].report.get("recall", 10)
    assert f"| popular | {pop:.4f} |" in test_rows


def test_append_creates_then_appends(tmp_path):
    path = tmp_path / "bench" / "RESULTS.md"
    append_results(path, "## first\n")
    append_results(path, "## second\n")
    text = path.read_text()
    assert text.startswith("# Results\n")
    assert text.index("## first") < text.index("## second")
    assert text.count("# Results") == 1


def test_unknown_model_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown model"):
        build_model("random", SMALL)
    with pytest.raises(ValueError, match="unknown model"):
        run(tmp_path, RunConfig(models=("popular", "random")), log=lambda _: None)


def test_bench_script_records_what_it_printed(tmp_path, capsys):
    script = load_bench_script()
    out = tmp_path / "RESULTS.md"
    argv = ["--synthetic", "--users", "100", "--movies", "80", "--als-factors", "4"]
    argv += ["--als-iterations", "2", "--models", "popular,als", "--record", "Tiny"]
    section = script.main([*argv, "--results", str(out)])
    printed = capsys.readouterr().out
    assert section in printed
    assert section in out.read_text()
    assert "| als |" in section and "| cooccurrence |" not in section
    assert "--users 100" in section


def test_bench_script_needs_a_data_source():
    script = load_bench_script()
    with pytest.raises(SystemExit):
        script.parse([])
