from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import analysis as an
from src.config import Source, StressPeriod


def make_rates(values: dict[str, list[float]], start: str = "2020-01-01") -> pd.DataFrame:
    n = len(next(iter(values.values())))
    return pd.DataFrame(values, index=pd.DatetimeIndex(pd.bdate_range(start, periods=n), name="date"))


# ------------------------------------------------------------------ basics


def test_log_returns_sign_and_size() -> None:
    rates = make_rates({"AAA": [100.0, 110.0, 99.0]})
    returns = an.log_returns(rates)
    # the dollar buys more local currency -> local currency weakened -> negative return
    assert returns["AAA"].iloc[0] == pytest.approx(np.log(100 / 110))
    assert returns["AAA"].iloc[1] == pytest.approx(np.log(110 / 99))
    assert len(returns) == 2


def test_indexed_performance_starts_at_100_and_halves_when_rate_doubles() -> None:
    rates = make_rates({"AAA": [10.0, 20.0, 5.0]})
    assert an.indexed_performance(rates)["AAA"].tolist() == pytest.approx([100.0, 50.0, 200.0])


def test_rolling_volatility_matches_a_hand_calculation() -> None:
    returns = pd.DataFrame({"AAA": [0.01, -0.01, 0.01]}, index=pd.bdate_range("2020-01-01", periods=3))
    vol = an.rolling_volatility(returns, window=2, trading_days=252)
    expected = np.std([0.01, -0.01], ddof=1) * np.sqrt(252) * 100
    assert np.isnan(vol["AAA"].iloc[0])
    assert vol["AAA"].iloc[1] == pytest.approx(expected)
    assert vol["AAA"].iloc[2] == pytest.approx(expected)


def test_correlation_and_mean_pairwise_correlation() -> None:
    base = np.array([0.01, -0.02, 0.015, 0.0, -0.01])
    returns = pd.DataFrame({"A": base, "B": 2 * base, "C": -base})
    corr = an.correlation_matrix(returns)
    assert corr.loc["A", "B"] == pytest.approx(1.0)
    assert corr.loc["A", "C"] == pytest.approx(-1.0)
    # pairs: AB=1, AC=-1, BC=-1 -> mean -1/3
    assert an.mean_pairwise_correlation(corr) == pytest.approx(-1 / 3)


# ------------------------------------------------------------------ drawdowns


def test_max_drawdown_with_recovery() -> None:
    # currency value path 1 -> 2 -> 1 -> 1.5 -> 3 (rates are the inverse)
    value = [1.0, 2.0, 1.0, 1.5, 3.0]
    rates = make_rates({"AAA": [1 / v for v in value]})
    row = an.max_drawdown_table(rates).iloc[0]
    assert row["max_drawdown_pct"] == pytest.approx(-50.0)
    assert row["peak_date"] == rates.index[1].date()
    assert row["trough_date"] == rates.index[2].date()
    assert row["recovery_date"] == rates.index[4].date()
    assert row["current_drawdown_pct"] == pytest.approx(0.0)


def test_max_drawdown_without_recovery_and_sorted_worst_first() -> None:
    rates = make_rates({"AAA": [1 / v for v in [2.0, 1.0]], "BBB": [1 / v for v in [1.0, 0.9]]})
    table = an.max_drawdown_table(rates)
    assert table["currency"].tolist() == ["AAA", "BBB"]
    assert table.loc[0, "recovery_date"] is None
    assert table.loc[0, "current_drawdown_pct"] == pytest.approx(-50.0)
    assert table.loc[1, "max_drawdown_pct"] == pytest.approx(-10.0)


def test_performance_summary_reports_both_directions_of_the_move() -> None:
    rates = make_rates({"AAA": [100.0, 110.0, 125.0, 100.0, 120.0]})
    returns = an.log_returns(rates)
    row = an.performance_summary(rates, returns, 252).iloc[0]
    assert row["usd_change_pct"] == pytest.approx(20.0)  # dollar up 20% in local terms
    assert row["local_value_change_pct"] == pytest.approx((100 / 120 - 1) * 100)
    assert row["annualised_vol_pct"] == pytest.approx(returns["AAA"].std() * np.sqrt(252) * 100)


# ------------------------------------------------------------------ regional benchmark


def test_weights_default_to_equal_and_normalise() -> None:
    assert an.normalised_weights(["A", "B"], None).tolist() == [0.5, 0.5]
    w = an.normalised_weights(["A", "B"], {"A": 3.0, "B": 1.0})
    assert w.tolist() == pytest.approx([0.75, 0.25])


def test_regional_factor_is_the_weighted_mean_of_returns() -> None:
    returns = pd.DataFrame({"A": [0.02, 0.0], "B": [0.0, 0.04]})
    factor = an.regional_factor(returns)
    assert factor.tolist() == pytest.approx([0.01, 0.02])
    weighted = an.regional_factor(returns, {"A": 3.0, "B": 1.0})
    assert weighted.tolist() == pytest.approx([0.015, 0.01])


def test_leave_one_out_factor_excludes_the_currency_itself() -> None:
    returns = pd.DataFrame({"A": [0.03, 0.0], "B": [0.01, 0.02], "C": [0.05, 0.04]})
    loo = an.leave_one_out_factors(returns)
    assert loo["A"].tolist() == pytest.approx([0.03, 0.03])  # mean of B and C
    assert loo["B"].tolist() == pytest.approx([0.04, 0.02])
    weighted = an.leave_one_out_factors(returns, {"A": 1.0, "B": 1.0, "C": 3.0})
    # for A: weights B=1, C=3 -> renormalised 0.25 / 0.75
    assert weighted["A"].tolist() == pytest.approx([0.25 * 0.01 + 0.75 * 0.05, 0.25 * 0.02 + 0.75 * 0.04])


def test_regional_index_compounds_the_factor() -> None:
    factor = pd.Series([np.log(1.1), np.log(1.1)], index=pd.bdate_range("2020-01-01", periods=2))
    assert an.regional_index(factor).tolist() == pytest.approx([110.0, 121.0])


# ------------------------------------------------------------------ regression


def test_ols_recovers_an_exact_linear_relationship() -> None:
    x = np.linspace(-0.02, 0.02, 50)
    y = 0.001 + 2.0 * x
    fit = an.ols_with_intercept(y, x)
    assert fit["beta"] == pytest.approx(2.0)
    assert fit["alpha"] == pytest.approx(0.001)
    assert fit["r_squared"] == pytest.approx(1.0)
    assert fit["resid_std"] == pytest.approx(0.0, abs=1e-12)


def test_ols_matches_scipy_on_noisy_data() -> None:
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, 500)
    y = 0.0002 + 0.7 * x + rng.normal(0, 0.005, 500)
    fit = an.ols_with_intercept(y, x)
    ref = stats.linregress(x, y)
    assert fit["beta"] == pytest.approx(ref.slope)
    assert fit["alpha"] == pytest.approx(ref.intercept)
    assert fit["r_squared"] == pytest.approx(ref.rvalue**2)


def test_newey_west_with_zero_lags_equals_white_hc0() -> None:
    rng = np.random.default_rng(2)
    n = 300
    x = rng.normal(0, 1, n)
    y = 1 + 0.5 * x + rng.normal(0, 1, n) * (1 + np.abs(x))
    design = np.column_stack([np.ones(n), x])
    coef = np.linalg.solve(design.T @ design, design.T @ y)
    resid = y - design @ coef
    bread = np.linalg.inv(design.T @ design)
    meat = sum(resid[i] ** 2 * np.outer(design[i], design[i]) for i in range(n))
    white = bread @ meat @ bread
    np.testing.assert_allclose(an.newey_west_cov(design, resid, 0), white, rtol=1e-10)


def test_hac_standard_error_is_close_to_classical_for_iid_noise() -> None:
    rng = np.random.default_rng(3)
    n = 5000
    x = rng.normal(0, 1, n)
    y = 0.3 * x + rng.normal(0, 1, n)
    fit = an.ols_with_intercept(y, x)
    classical = fit["resid_std"] / np.sqrt(((x - x.mean()) ** 2).sum())
    assert fit["beta_se"] == pytest.approx(classical, rel=0.1)


def test_hac_lag_rule_of_thumb() -> None:
    assert an.default_hac_lags(100) == 4
    assert an.default_hac_lags(2300) == 8


def test_regional_regressions_recover_known_loadings() -> None:
    rng = np.random.default_rng(4)
    n = 1500
    idx = pd.bdate_range("2020-01-01", periods=n)
    common = rng.normal(0, 0.004, n)
    returns = pd.DataFrame(
        {
            "A": 1.5 * common + rng.normal(0, 0.0005, n),
            "B": 0.5 * common + rng.normal(0, 0.003, n),
            "C": common + rng.normal(0, 0.001, n),
            "D": common + rng.normal(0, 0.001, n),
        },
        index=idx,
    )
    factors = an.leave_one_out_factors(returns)
    table, resid = an.regional_regressions(returns, factors, 252)
    table = table.set_index("currency")
    # A's leave-one-out factor is the mean of B, C, D: (0.5+1+1)/3 of the common shock plus the
    # average of their own noise. That noise makes the regressor noisy, so the estimated beta is
    # pulled toward zero (attenuation) by signal_var / (signal_var + noise_var).
    loading = (0.5 + 1 + 1) / 3
    signal_var = (loading * 0.004) ** 2
    noise_var = (0.003**2 + 0.001**2 + 0.001**2) / 9
    expected_beta = (1.5 / loading) * signal_var / (signal_var + noise_var)
    assert table.loc["A", "beta"] == pytest.approx(expected_beta, rel=0.05)
    assert table.loc["A", "r_squared"] > 0.8
    assert table.loc["B", "r_squared"] < table.loc["A", "r_squared"]
    assert resid.mean().abs().max() < 1e-12  # intercept removed
    # residuals are orthogonal to the regressor by construction of OLS
    assert abs(np.corrcoef(resid["A"], factors["A"])[0, 1]) < 1e-10
    assert (table["country_specific_vol_pct"] < table["total_vol_pct"]).all()


# ------------------------------------------------------------------ residual episodes


def test_robust_z_scores_flag_outliers_and_handle_constant_series() -> None:
    base = np.tile([1e-3, -1e-3, 0.0], 34)  # median 0, median absolute deviation 1e-3
    series = pd.Series(np.append(base, 0.02), index=pd.bdate_range("2020-01-01", periods=len(base) + 1))
    z = an.robust_z_scores(series)
    assert z.iloc[-1] == pytest.approx(0.02 / (1.4826 * 1e-3))
    assert an.robust_z_scores(pd.Series(0.0, index=series.index)).isna().all()


def test_residual_episodes_group_nearby_days_and_split_distant_ones() -> None:
    n = 200
    idx = pd.bdate_range("2020-01-01", periods=n)
    resid = pd.Series(np.tile([1e-3, -1e-3], n // 2), index=idx)
    resid.iloc[50] = -0.03  # two close days -> one episode, weaker than region
    resid.iloc[52] = -0.02
    resid.iloc[150] = 0.025  # far away -> second episode, stronger than region
    episodes = an.residual_episodes(pd.DataFrame({"AAA": resid}), z_threshold=4.0, gap_days=7)
    assert len(episodes) == 2
    first, second = episodes.iloc[0], episodes.iloc[1]
    assert first["flagged_days"] == 2
    assert first["peak_date"] == idx[50].date()
    assert first["direction"] == "weaker than region"
    expected = np.expm1(resid.iloc[[50, 52]].sum()) * 100
    assert first["cumulative_residual_pct"] == pytest.approx(expected)
    assert second["flagged_days"] == 1
    assert second["direction"] == "stronger than region"


def test_residual_episodes_empty_when_nothing_is_unusual() -> None:
    idx = pd.bdate_range("2020-01-01", periods=100)
    resid = pd.DataFrame({"AAA": np.tile([1e-3, -1e-3], 50)}, index=idx)
    out = an.residual_episodes(resid, 4.0, 7)
    assert out.empty and list(out.columns) == an.EPISODE_COLUMNS


# ------------------------------------------------------------------ stress windows


def test_stress_window_components_add_up_in_log_terms(synthetic_rates: pd.DataFrame) -> None:
    rates = synthetic_rates.loc["2019-01-01":"2021-12-31"]
    returns = an.log_returns(rates)
    factors = an.leave_one_out_factors(returns)
    regression, _ = an.regional_regressions(returns, factors, 252)
    period = StressPeriod(
        "test",
        "Test window",
        pd.Timestamp("2020-03-02").date(),
        pd.Timestamp("2020-04-30").date(),
        "x",
        (Source("t", "u"),),
    )
    outside = StressPeriod(
        "out", "Outside", pd.Timestamp("2030-01-01").date(), pd.Timestamp("2030-02-01").date(), "x", ()
    )
    by_ccy, summary = an.stress_window_tables(
        returns, factors, regression, [period, outside], 252, an.mean_pairwise_correlation(returns.corr())
    )
    assert summary["window_key"].tolist() == ["test"]  # the out-of-sample window is skipped
    mask = (returns.index >= "2020-03-02") & (returns.index <= "2020-04-30")
    assert (by_ccy["n_days"] == mask.sum()).all()
    for _, row in by_ccy.iterrows():
        total = np.log1p(row["local_change_pct"] / 100)
        parts = np.log1p(row["regional_component_pct"] / 100) + np.log1p(row["country_specific_pct"] / 100)
        assert total == pytest.approx(parts)
        assert total == pytest.approx(returns.loc[mask, row["currency"]].sum())
    assert 0 < summary["average_vol_pct"].iloc[0] < 100


def test_horizon_correlation_reveals_a_timing_lag_that_daily_returns_hide() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.01, 6000)
    y = np.roll(x, 1)  # the second series reacts one day later (a timing difference)
    value = pd.DataFrame(
        {"A": np.cumsum(x), "B": np.cumsum(y)}, index=pd.bdate_range("2000-01-03", periods=6000)
    )
    rates = np.exp(-value)  # rates are local per USD, so the currency value is 1 / rate
    daily = an.correlation_matrix(an.log_returns(rates)).loc["A", "B"]
    weekly = an.horizon_correlation(rates, 5).loc["A", "B"]
    assert abs(daily) < 0.05
    assert weekly == pytest.approx(0.8, abs=0.06)  # 4 of 5 days overlap after a one-day shift


def test_horizon_of_one_equals_the_daily_correlation(synthetic_rates: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        an.horizon_correlation(synthetic_rates, 1), an.correlation_matrix(an.log_returns(synthetic_rates))
    )


def test_mean_correlation_with_others_excludes_the_diagonal() -> None:
    corr = pd.DataFrame(
        [[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]], index=list("ABC"), columns=list("ABC")
    )
    result = an.mean_correlation_with_others(corr)
    assert (
        result["A"] == pytest.approx(0.3)
        and result["B"] == pytest.approx(0.4)
        and result["C"] == pytest.approx(0.5)
    )
