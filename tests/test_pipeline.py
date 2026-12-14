"""End-to-end tests on SYNTHETIC data served by a fake API session (no network)."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

import main as cli
from src import report, visualization
from src.cleaning import DataQualityError
from src.config import Config
from src.data import DataFetchError
from src.pipeline import PipelineResults, analyse, run_pipeline
from tests.synthetic import FIXED_NOW, FakeSession

README_TEMPLATE = (
    "# Title\n\nbefore\n\n<!-- FINDINGS:START -->\nplaceholder\n<!-- FINDINGS:END -->\n\nafter\n"
)


@pytest.fixture()
def run(cfg: Config, synthetic_rates: pd.DataFrame) -> tuple[PipelineResults, Config]:
    cfg.output.readme_path.write_text(README_TEMPLATE, encoding="utf-8")
    results = run_pipeline(cfg, session=FakeSession(synthetic_rates), now=FIXED_NOW)
    return results, cfg


def test_pipeline_writes_all_outputs(run: tuple[PipelineResults, Config]) -> None:
    results, cfg = run
    tables = {p.name for p in cfg.output.tables_dir.glob("*.csv")}
    assert {
        "data_quality.csv",
        "rates_clean.csv",
        "performance_summary.csv",
        "correlation_matrix.csv",
        "regional_regression.csv",
        "residual_episodes.csv",
        "stress_summary.csv",
        "procurement_schedule.csv",
        "budget_uncertainty.csv",
        "scenarios.csv",
        "max_drawdown.csv",
    } <= tables
    figures = sorted(p.name for p in cfg.output.figures_dir.glob("*.png"))
    assert figures == sorted(visualization.FIGURE_FILES.values())
    assert all(p.stat().st_size > 5_000 for p in results.figures)
    assert cfg.output.findings_path.is_file()


def test_pipeline_is_deterministic(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    first = run_pipeline(cfg, session=FakeSession(synthetic_rates), now=FIXED_NOW, make_figures=False)
    second = run_pipeline(cfg, offline=True, now=FIXED_NOW, make_figures=False)
    pd.testing.assert_frame_equal(first.regression, second.regression)
    pd.testing.assert_frame_equal(first.uncertainty, second.uncertainty)


def test_second_run_uses_the_cache(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    run_pipeline(cfg, session=FakeSession(synthetic_rates), now=FIXED_NOW, make_figures=False)
    again = FakeSession(synthetic_rates)
    run_pipeline(cfg, session=again, now=FIXED_NOW, make_figures=False)
    assert again.calls == []


def test_planted_jump_is_found_as_an_episode(run: tuple[PipelineResults, Config]) -> None:
    results, _ = run
    thb = results.episodes[results.episodes["currency"] == "THB"]
    assert any(
        pd.Timestamp(r.start) <= pd.Timestamp("2021-06-15") <= pd.Timestamp(r.end) for r in thb.itertuples()
    )
    hit = thb[thb["peak_date"] == date(2021, 6, 15)]
    assert not hit.empty and (hit["cumulative_residual_pct"] < -4).all()


def test_stress_windows_are_computed(run: tuple[PipelineResults, Config]) -> None:
    results, cfg = run
    assert set(results.stress_summary["window_key"]) == {p.key for p in cfg.stress_periods}
    assert len(results.stress_by_currency) == len(cfg.stress_periods) * len(cfg.codes)


def test_findings_are_generated_from_results(run: tuple[PipelineResults, Config]) -> None:
    results, cfg = run
    text = cfg.output.findings_path.read_text(encoding="utf-8")
    for heading in [
        "## 1. Data used",
        "### Finding 1",
        "### Finding 5",
        "## 3. Economic interpretation",
        "## 5. Limitations",
        "## 7. Stress-window",
    ]:
        assert heading in text
    top = results.uncertainty.iloc[0]
    assert f"{top['currency']} (" in text
    assert "\u2014" not in text
    assert not re.search(r"\bnan\b", text.lower())  # no unformatted missing values leak through
    for period in cfg.stress_periods:
        assert period.sources[0].url in text


def test_readme_block_is_replaced_and_surroundings_kept(run: tuple[PipelineResults, Config]) -> None:
    _, cfg = run
    text = cfg.output.readme_path.read_text(encoding="utf-8")
    assert "placeholder" not in text
    assert text.startswith("# Title\n\nbefore") and text.rstrip().endswith("after")
    assert text.count("<!-- FINDINGS:START -->") == 1 and text.count("<!-- FINDINGS:END -->") == 1
    assert text.count("\n- **") == 5


def test_update_readme_without_markers_is_a_noop(tmp_path) -> None:
    path = tmp_path / "README.md"
    path.write_text("no markers here", encoding="utf-8")
    assert report.update_readme(path, ["x"], date(2026, 1, 1), date(2026, 1, 1)) is False
    assert path.read_text(encoding="utf-8") == "no markers here"
    assert report.update_readme(tmp_path / "missing.md", ["x"], date(2026, 1, 1), date(2026, 1, 1)) is False


def test_analyse_has_no_side_effects(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    quality = pd.DataFrame()
    results = analyse(synthetic_rates, quality, pd.DataFrame(), cfg)
    assert not list(cfg.output.tables_dir.glob("*")) if cfg.output.tables_dir.exists() else True
    assert results.regression["r_squared"].between(0, 1).all()


def test_markdown_table_and_percent_helpers() -> None:
    assert (
        report.pct(3.456) == "+3.5%"
        and report.pct(-3.456) == "-3.5%"
        and report.pct(3.456, signed=False) == "3.5%"
    )
    table = report.md_table(["A", "B"], [["1", "2"]])
    assert table.splitlines() == ["| A | B |", "| --- | --- |", "| 1 | 2 |"]


def test_colours_are_stable_per_currency_and_extras_are_assigned() -> None:
    full = visualization.colors_for(["IDR", "MYR", "PHP", "SGD", "THB", "VND"])
    subset = visualization.colors_for(["THB", "IDR"])
    assert subset["THB"] == full["THB"] and subset["IDR"] == full["IDR"]
    extra = visualization.colors_for(["IDR", "KHR"])
    assert extra["KHR"] not in (extra["IDR"],)


def test_source_note_is_built_from_the_data_actually_used(run: tuple[PipelineResults, Config]) -> None:
    results, _ = run
    note = visualization.source_note(results.quality)
    assert "ECB" in note and "Monetary Authority" in note and "VND" in note and "Data to" in note


def test_no_figures_flag_skips_charts(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    results = run_pipeline(cfg, session=FakeSession(synthetic_rates), now=FIXED_NOW, make_figures=False)
    assert results.figures == []
    assert not cfg.output.figures_dir.exists() or not list(cfg.output.figures_dir.glob("*.png"))


def test_pipeline_fails_clearly_when_data_cannot_be_fetched(
    cfg: Config, synthetic_rates: pd.DataFrame
) -> None:
    broken = FakeSession(synthetic_rates, always_fail=True)
    with pytest.raises(DataFetchError):
        run_pipeline(cfg, session=broken, now=FIXED_NOW, make_figures=False)


def test_pipeline_fails_clearly_when_too_little_data(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    short = replace(cfg, data=replace(cfg.data, end_date=date(2018, 3, 1)))
    with pytest.raises(DataQualityError):
        run_pipeline(short, session=FakeSession(synthetic_rates), now=FIXED_NOW, make_figures=False)


def test_cli_returns_nonzero_on_bad_config(tmp_path, capsys) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("data: {}\n", encoding="utf-8")
    assert cli.main(["--config", str(bad)]) == 1


def test_cli_rejects_conflicting_flags() -> None:
    assert cli.main(["--refresh", "--offline"]) == 2


def test_robustness_check_is_reported_and_saved(run: tuple[PipelineResults, Config]) -> None:
    results, cfg = run
    text = cfg.output.findings_path.read_text(encoding="utf-8")
    assert "Robustness to timing" in text and "5-day" in text
    assert (cfg.output.tables_dir / "correlation_matrix_horizon.csv").is_file()
    assert results.horizon_correlation.shape == results.correlation.shape
