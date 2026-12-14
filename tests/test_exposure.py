from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import exposure as ex
from src.config import ExposureConfig

CFG = ExposureConfig(
    annual_usd_procurement=12_000_000, installments_per_year=12, payment_timing="first", shocks=(0.05, 0.15)
)
COUNTRIES = {"AAA": "Aland", "BBB": "Bland"}


def step_rates() -> pd.DataFrame:
    """AAA: 100 in H1 2020, 110 from July 2020 onward. BBB: constant 50. Weekdays 2020-2021."""
    index = pd.DatetimeIndex(pd.bdate_range("2020-01-01", "2021-12-31"), name="date")
    aaa = np.where(index < "2020-07-01", 100.0, 110.0)
    return pd.DataFrame({"AAA": aaa, "BBB": 50.0}, index=index)


def test_payment_dates_first_and_last_business_day() -> None:
    index = pd.DatetimeIndex(pd.bdate_range("2020-01-01", "2020-12-31"))
    first = ex.payment_dates(index, 12, "first")
    last = ex.payment_dates(index, 12, "last")
    assert len(first) == len(last) == 12
    assert first[0] == pd.Timestamp("2020-01-01") and first[1] == pd.Timestamp("2020-02-03")
    assert last[0] == pd.Timestamp("2020-01-31") and last[1] == pd.Timestamp("2020-02-28")


def test_quarterly_installments_fall_in_jan_apr_jul_oct() -> None:
    index = pd.DatetimeIndex(pd.bdate_range("2020-01-01", "2020-12-31"))
    assert ex.payment_dates(index, 4, "first").month.tolist() == [1, 4, 7, 10]


def test_schedule_costs_and_deviation_match_hand_calculation() -> None:
    schedule = ex.procurement_schedule(step_rates(), COUNTRIES, CFG)
    aaa = schedule[(schedule["currency"] == "AAA") & (schedule["year"] == 2020)]
    assert len(aaa) == 12
    assert aaa["installment_usd"].iloc[0] == pytest.approx(1_000_000)
    assert aaa["budget_rate_lcu_per_usd"].eq(100.0).all()  # first observation of the year
    assert aaa["deviation_pct"].iloc[:6].eq(0.0).all()
    assert aaa["deviation_pct"].iloc[6:].tolist() == pytest.approx([10.0] * 6)
    assert aaa["cost_lcu"].iloc[0] == pytest.approx(100_000_000)
    assert aaa["cost_lcu"].iloc[11] == pytest.approx(110_000_000)
    assert aaa["country"].iloc[0] == "Aland"


def test_budget_resets_each_year() -> None:
    schedule = ex.procurement_schedule(step_rates(), COUNTRIES, CFG)
    aaa21 = schedule[(schedule["currency"] == "AAA") & (schedule["year"] == 2021)]
    assert aaa21["budget_rate_lcu_per_usd"].eq(110.0).all()
    assert aaa21["deviation_pct"].eq(0.0).all()


def test_annual_summary_variance() -> None:
    schedule = ex.procurement_schedule(step_rates(), COUNTRIES, CFG)
    annual = ex.annual_summary(schedule, CFG).set_index(["currency", "year"])
    row = annual.loc[("AAA", 2020)]
    # (6 x 100 + 6 x 110) / (12 x 100) - 1 = 5%
    assert row["variance_pct"] == pytest.approx(5.0)
    assert row["installments_paid"] == 12 and row["complete_year"]
    assert row["budget_cost_lcu"] == pytest.approx(12_000_000 * 100)
    assert row["actual_cost_lcu"] == pytest.approx(6 * 1_000_000 * 100 + 6 * 1_000_000 * 110)
    assert annual.loc[("BBB", 2020), "variance_pct"] == pytest.approx(0.0)


def test_a_sample_starting_mid_year_has_no_valid_budget_for_that_year() -> None:
    rates = step_rates().loc["2020-05-04":]
    schedule = ex.procurement_schedule(rates, COUNTRIES, CFG)
    assert not schedule[schedule["year"] == 2020]["budget_valid"].any()
    annual = ex.annual_summary(schedule, CFG)
    assert not annual[annual["year"] == 2020]["complete_year"].any()
    uncertainty = ex.budget_uncertainty(schedule, annual)
    assert uncertainty["installments"].eq(12).all()  # only 2021 counts


def test_uncertainty_ranks_the_more_volatile_market_first() -> None:
    rates = step_rates()
    rates["BBB"] = np.where(rates.index.month % 2 == 0, 50.0, 60.0)  # alternates month to month
    schedule = ex.procurement_schedule(rates, COUNTRIES, CFG)
    table = ex.budget_uncertainty(schedule, ex.annual_summary(schedule, CFG))
    assert table["currency"].tolist() == ["BBB", "AAA"]
    assert table["rank_by_std"].tolist() == [1, 2]
    aaa = table.set_index("currency").loc["AAA"]
    assert aaa["worst_overrun_pct"] == pytest.approx(10.0)
    assert aaa["worst_underrun_pct"] == pytest.approx(0.0)
    assert aaa["worst_annual_variance_pct"] == pytest.approx(5.0)


def test_scenarios_combine_the_shock_with_the_move_already_seen() -> None:
    rates = step_rates()
    schedule = ex.procurement_schedule(rates, COUNTRIES, CFG)
    scenarios = ex.shock_scenarios(rates, schedule, CFG)
    row = scenarios[(scenarios["currency"] == "AAA") & (scenarios["shock_pct"] == 15.0)].iloc[0]
    assert row["reference_rate_lcu_per_usd"] == 110.0
    assert row["scenario_rate_lcu_per_usd"] == pytest.approx(110.0 * 1.15)
    assert row["budget_rate_latest_year"] == 110.0  # 2021 budget
    assert row["reference_vs_budget_pct"] == pytest.approx(0.0)
    assert row["scenario_vs_budget_pct"] == pytest.approx(15.0)
    assert row["annual_cost_in_scenario_lcu"] == pytest.approx(12_000_000 * 110 * 1.15)
    # history: 24 installments, 6 at +10%, the rest at 0
    five = scenarios[(scenarios["currency"] == "AAA") & (scenarios["shock_pct"] == 5.0)].iloc[0]
    assert five["history_share_installments_ge_shock_pct"] == pytest.approx(6 / 24 * 100)
    assert row["history_share_installments_ge_shock_pct"] == pytest.approx(0.0)
    assert row["history_worst_overrun_pct"] == pytest.approx(10.0)


def test_scenario_budget_is_missing_when_the_latest_year_starts_mid_year() -> None:
    rates = step_rates().loc["2020-01-01":"2021-12-31"]
    rates = pd.concat([rates.loc[:"2020-12-31"], rates.loc["2021-03-01":]])
    schedule = ex.procurement_schedule(rates, COUNTRIES, CFG)
    scenarios = ex.shock_scenarios(rates, schedule, CFG)
    assert scenarios["budget_rate_latest_year"].isna().all()
