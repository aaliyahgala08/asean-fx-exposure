from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from src.config import ConfigError, load_config, parse_config
from tests.conftest import ROOT


@pytest.fixture()
def raw() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def test_shipped_config_loads_and_matches_the_documented_design() -> None:
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.codes == ["IDR", "MYR", "PHP", "SGD", "THB", "VND"]
    vnd = cfg.data.currencies[-1]
    assert (vnd.provider, vnd.fallback_provider) == ("MAS", "BLEND")
    assert cfg.data.end_date is None
    assert cfg.exposure.annual_usd_procurement == 10_000_000
    assert cfg.exposure.shocks == (0.05, 0.10, 0.15)
    assert len(cfg.stress_periods) == 4
    assert all(p.sources for p in cfg.stress_periods), "every stress window needs cited sources"


def test_relative_paths_resolve_against_the_config_folder() -> None:
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.data.cache_dir == ROOT / "data/raw"
    assert cfg.output.findings_path == ROOT / "research/findings.md"


def test_missing_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_too_few_currencies_rejected(raw: dict) -> None:
    raw["data"]["currencies"] = {k: raw["data"]["currencies"][k] for k in ("IDR", "MYR")}
    with pytest.raises(ConfigError, match="At least 3"):
        parse_config(raw, ROOT)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("cleaning", "calendar"), "weekly", "calendar"),
        (("exposure", "installments_per_year"), 5, "installments_per_year"),
        (("exposure", "payment_timing"), "middle", "payment_timing"),
        (("data", "end_date"), "2017-01-01", "after data.start_date"),
        (("exposure", "annual_usd_procurement"), -1, "positive"),
        (("data", "start_date"), "01/02/2018", "YYYY-MM-DD"),
    ],
)
def test_invalid_values_are_rejected(raw: dict, path: tuple[str, str], value: object, message: str) -> None:
    raw = deepcopy(raw)
    raw[path[0]][path[1]] = value
    with pytest.raises(ConfigError, match=message):
        parse_config(raw, ROOT)


def test_benchmark_weights_must_cover_exactly_the_configured_currencies(raw: dict) -> None:
    raw["analysis"]["benchmark_weights"] = {"IDR": 1, "MYR": 1}
    with pytest.raises(ConfigError, match="benchmark_weights"):
        parse_config(raw, ROOT)


def test_stress_period_must_end_after_it_starts(raw: dict) -> None:
    raw["stress_periods"][0]["end"] = raw["stress_periods"][0]["start"]
    with pytest.raises(ConfigError, match="must end after"):
        parse_config(raw, ROOT)


def test_unknown_quote_convention_rejected(raw: dict) -> None:
    raw["data"]["currencies"]["IDR"]["quote_convention"] = "sideways"
    with pytest.raises(ConfigError, match="quote_convention"):
        parse_config(raw, ROOT)


def test_currency_without_provider_rejected(raw: dict) -> None:
    del raw["data"]["currencies"]["IDR"]["provider"]
    with pytest.raises(ConfigError, match="provider"):
        parse_config(raw, ROOT)


def test_robustness_horizon_default_and_validation(raw: dict) -> None:
    assert parse_config(deepcopy(raw), ROOT).analysis.robustness_horizon_days == 5
    bad = deepcopy(raw)
    bad["analysis"]["robustness_horizon_days"] = 1
    with pytest.raises(ConfigError, match="at least 2"):
        parse_config(bad, ROOT)
