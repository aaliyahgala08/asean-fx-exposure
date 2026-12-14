"""Shared fixtures. All market data used in tests is synthetic (see tests/synthetic.py)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from src.config import Config, load_config
from tests.synthetic import make_synthetic_rates

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def synthetic_rates() -> pd.DataFrame:
    return make_synthetic_rates()


@pytest.fixture()
def cfg(tmp_path: Path) -> Config:
    """The shipped config.yaml with cache and output folders moved into a temp directory."""
    base = load_config(ROOT / "config.yaml")
    return replace(
        base,
        data=replace(base.data, cache_dir=tmp_path / "cache", backoff_seconds=0.0),
        output=replace(
            base.output,
            figures_dir=tmp_path / "figures",
            tables_dir=tmp_path / "tables",
            findings_path=tmp_path / "findings.md",
            readme_path=tmp_path / "README.md",
            figure_dpi=60,
        ),
        root=tmp_path,
    )


def to_long(rates: pd.DataFrame) -> pd.DataFrame:
    """Convert a wide rates table to the long format the downloader produces."""
    long = rates.reset_index(names="date").melt(id_vars="date", var_name="currency", value_name="rate")
    return long.sort_values(["date", "currency"]).reset_index(drop=True)
