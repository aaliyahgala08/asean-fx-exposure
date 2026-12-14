from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cleaning import (
    DataQualityError,
    align_calendar,
    clean_rates,
    clip_window,
    drop_invalid,
    drop_weekends,
    flag_large_moves,
    normalise_quotes,
    to_wide,
)
from src.config import Config, CurrencySpec
from tests.conftest import to_long


def frame(values: dict[str, list[float]], start: str = "2020-01-06") -> pd.DataFrame:
    index = pd.bdate_range(start, periods=len(next(iter(values.values()))))
    return pd.DataFrame(values, index=pd.DatetimeIndex(index, name="date"))


def test_to_wide_pivots_dedupes_and_orders_columns() -> None:
    long = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-02", "2020-01-02"]),
            "currency": ["MYR", "IDR", "IDR", "MYR"],
            "rate": [4.0, 14000.0, 14000.0, 4.0],
        }
    )
    wide = to_wide(long, ["IDR", "MYR"])
    assert list(wide.columns) == ["IDR", "MYR"]
    assert len(wide) == 1


def test_to_wide_requires_every_configured_currency() -> None:
    long = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]), "currency": ["IDR"], "rate": [14000.0]})
    with pytest.raises(DataQualityError, match="MYR"):
        to_wide(long, ["IDR", "MYR"])


def test_normalise_quotes_inverts_usd_per_local_series_only() -> None:
    wide = frame({"AAA": [0.5, 0.25], "BBB": [2.0, 4.0]})
    specs = (
        CurrencySpec("AAA", "a", "ECB", quote_convention="usd_per_local"),
        CurrencySpec("BBB", "b", "ECB"),
    )
    out = normalise_quotes(wide, specs)
    assert out["AAA"].tolist() == [2.0, 4.0]
    assert out["BBB"].tolist() == [2.0, 4.0]
    assert wide["AAA"].tolist() == [0.5, 0.25]  # input untouched


def test_drop_invalid_blanks_zero_negative_and_infinite_rates() -> None:
    wide = frame({"AAA": [1.0, 0.0, -2.0, np.inf, 3.0]})
    assert drop_invalid(wide)["AAA"].isna().tolist() == [False, True, True, True, False]


def test_clip_window_removes_the_prior_day_seed_row() -> None:
    wide = frame({"AAA": [1.0, 2.0, 3.0]}, start="2019-12-30")
    clipped = clip_window(wide, pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01"))
    assert clipped.index.tolist() == [pd.Timestamp("2020-01-01")]


def test_drop_weekends() -> None:
    index = pd.date_range("2020-01-03", periods=4)  # Fri Sat Sun Mon
    wide = pd.DataFrame({"AAA": [1.0, 1.0, 1.0, 2.0]}, index=index)
    assert drop_weekends(wide).index.day_of_week.tolist() == [4, 0]


def test_flag_large_moves_lists_big_jumps_but_not_small_ones() -> None:
    wide = frame({"AAA": [100.0, 101.0, 112.0, 112.5], "BBB": [1.0, 1.0, 1.0, 1.0]})
    flagged = flag_large_moves(wide, 0.05)
    assert flagged["currency"].tolist() == ["AAA"]
    assert flagged["move_pct"].iloc[0] == pytest.approx((112 / 101 - 1) * 100)


def test_intersection_calendar_drops_days_missing_in_any_currency() -> None:
    wide = frame({"AAA": [1.0, 2.0, 3.0, 4.0], "BBB": [1.0, np.nan, 3.0, 4.0]})
    aligned = align_calendar(wide, "intersection", max_ffill_days=3)
    assert len(aligned) == 3
    assert aligned.notna().all().all()


def test_union_ffill_fills_short_gaps_only() -> None:
    wide = frame({"AAA": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "BBB": [1.0, np.nan, np.nan, np.nan, np.nan, 6.0]})
    aligned = align_calendar(wide, "union_ffill", max_ffill_days=2)
    # BBB can be carried for 2 rows (days 2-3); days 4-5 stay missing and are dropped.
    assert aligned.index.tolist() == [wide.index[i] for i in (0, 1, 2, 5)]
    assert aligned["BBB"].tolist() == [1.0, 1.0, 1.0, 6.0]


def test_unknown_calendar_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown calendar"):
        align_calendar(frame({"AAA": [1.0]}), "monthly", 1)


def test_clean_rates_end_to_end(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    long = to_long(synthetic_rates)
    # add weekend rows like a blended feed would and a duplicated date
    sat = long[long["date"] == "2018-01-05"].assign(date=pd.Timestamp("2018-01-06"))
    long = pd.concat([long, sat, long.iloc[:6]], ignore_index=True)
    provenance = {code: {"provider": "ECB", "fallback_used": False} for code in cfg.codes}
    result = clean_rates(
        long, cfg.data.currencies, cfg.cleaning, pd.Timestamp("2018-01-01"), None, provenance
    )
    assert list(result.rates.columns) == cfg.codes
    assert result.rates.index.day_of_week.max() < 5
    assert not result.rates.index.duplicated().any()
    assert result.rates.notna().all().all()
    quality = result.quality.set_index("currency")
    assert quality.loc["IDR", "observations_final"] == len(result.rates)
    assert quality.loc["IDR", "source_used"] == "ECB"
    assert set(quality.columns) >= {
        "first_date",
        "last_date",
        "longest_gap_calendar_days",
        "large_moves_flagged",
    }


def test_clean_rates_reports_calendar_drops(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    long = to_long(synthetic_rates)
    long = long[~((long["currency"] == "VND") & (long["date"] == "2019-03-06"))]  # VND missing one day
    result = clean_rates(long, cfg.data.currencies, cfg.cleaning, pd.Timestamp("2018-01-01"), None)
    assert pd.Timestamp("2019-03-06") not in result.rates.index
    quality = result.quality.set_index("currency")
    assert quality.loc["IDR", "dropped_by_calendar"] == 1
    assert quality.loc["VND", "dropped_by_calendar"] == 0


def test_clean_rates_rejects_too_little_data(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    long = to_long(synthetic_rates)
    with pytest.raises(DataQualityError, match="aligned observations"):
        clean_rates(
            long, cfg.data.currencies, cfg.cleaning, pd.Timestamp("2018-01-01"), pd.Timestamp("2018-03-01")
        )


def test_clean_rates_rejects_a_currency_with_no_data_in_the_window(
    cfg: Config, synthetic_rates: pd.DataFrame
) -> None:
    long = to_long(synthetic_rates)
    long = long[~((long["currency"] == "VND") & (long["date"] >= "2020-01-01"))]
    with pytest.raises(DataQualityError, match="VND"):
        clean_rates(long, cfg.data.currencies, cfg.cleaning, pd.Timestamp("2021-01-01"), None)
