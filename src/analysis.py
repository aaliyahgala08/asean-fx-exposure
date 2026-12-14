"""Quantitative analysis of daily exchange rates.

Conventions used throughout
- `rates` hold local currency units per 1 USD (higher = weaker local currency).
- A currency's *value* is USD per local unit, i.e. 1 / rate.
- Returns are log changes in that value. A negative return means the local currency weakened
  against the dollar (the dollar strengthened); a positive return means it strengthened.
- Volatilities are annualised and expressed in percent; "_pct" columns are percentages.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.config import StressPeriod

log = logging.getLogger(__name__)

MIN_STRESS_DAYS = 5
MIN_CORR_DAYS = 10


# ----------------------------------------------------------------------------- basics


def log_returns(rates: pd.DataFrame) -> pd.DataFrame:
    """Daily log return of each currency's USD value (negative = local currency weakened)."""
    return np.log(1.0 / rates).diff().dropna(how="any")


def indexed_performance(rates: pd.DataFrame, base: float = 100.0) -> pd.DataFrame:
    """USD value of each currency rebased to `base` on the first date (below base = weaker)."""
    value = 1.0 / rates
    return value / value.iloc[0] * base


def rolling_volatility(returns: pd.DataFrame, window: int, trading_days: int) -> pd.DataFrame:
    """Rolling standard deviation of daily returns, annualised, in percent."""
    return returns.rolling(window).std() * np.sqrt(trading_days) * 100


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of daily returns."""
    return returns.corr()


def horizon_correlation(rates: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """Correlation of non-overlapping returns over `horizon_days` aligned observations.

    Series struck at different times of day look less correlated day to day than they are,
    because each day's news reaches them in different days' prices. Longer horizons dilute
    that timing effect, so comparing this matrix with the daily one is a robustness check.
    """
    value = np.log(1.0 / rates)
    sampled = value.iloc[::horizon_days]
    return sampled.diff().dropna().corr()


def mean_correlation_with_others(corr: pd.DataFrame) -> pd.Series:
    """Average correlation of each currency with the other currencies in the matrix."""
    n = len(corr)
    return (corr.sum() - 1.0) / (n - 1)


def mean_pairwise_correlation(corr: pd.DataFrame) -> float:
    """Average of the off-diagonal entries of a correlation matrix."""
    values = corr.to_numpy()
    n = values.shape[0]
    if n < 2:
        return float("nan")
    return float((values.sum() - np.trace(values)) / (n * (n - 1)))


# ----------------------------------------------------------------------------- drawdowns


def _drawdown_stats(value: pd.Series) -> dict[str, object]:
    peak = value.cummax()
    drawdown = value / peak - 1.0
    trough_date = drawdown.idxmin()
    before = value.loc[:trough_date]
    peak_date = before.idxmax()
    after = value.loc[trough_date:]
    recovered = after[after >= before.max()]
    return {
        "max_drawdown_pct": float(drawdown.min() * 100),
        "peak_date": peak_date.date(),
        "trough_date": trough_date.date(),
        "recovery_date": recovered.index[0].date() if len(recovered) else None,
        "current_drawdown_pct": float(drawdown.iloc[-1] * 100),
    }


def max_drawdown_table(rates: pd.DataFrame) -> pd.DataFrame:
    """Largest fall of each currency's USD value from a previous peak, with dates."""
    value = 1.0 / rates
    rows = [{"currency": code, **_drawdown_stats(value[code])} for code in value.columns]
    return pd.DataFrame(rows).sort_values("max_drawdown_pct").reset_index(drop=True)


def performance_summary(rates: pd.DataFrame, returns: pd.DataFrame, trading_days: int) -> pd.DataFrame:
    """Start/end levels, total move versus USD, full-sample volatility and worst drawdown."""
    drawdowns = max_drawdown_table(rates).set_index("currency")["max_drawdown_pct"]
    rows = []
    for code in rates.columns:
        start, end = float(rates[code].iloc[0]), float(rates[code].iloc[-1])
        rows.append(
            {
                "currency": code,
                "first_date": rates.index[0].date(),
                "last_date": rates.index[-1].date(),
                "rate_start": start,
                "rate_end": end,
                "usd_change_pct": (end / start - 1) * 100,
                "local_value_change_pct": (start / end - 1) * 100,
                "annualised_vol_pct": float(returns[code].std() * np.sqrt(trading_days) * 100),
                "max_drawdown_pct": float(drawdowns[code]),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- regional benchmark


def normalised_weights(columns: Sequence[str], weights: dict[str, float] | None) -> pd.Series:
    """Weights that sum to 1 (equal weights when none are given)."""
    if weights is None:
        raw = pd.Series(1.0, index=list(columns))
    else:
        raw = pd.Series({code: float(weights[code]) for code in columns})
    return raw / raw.sum()


def regional_factor(returns: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """Weighted average of the currencies' log returns.

    This is the log change of a geometric-weighted basket of the currencies' USD values, so
    its cumulative sum is a transparent regional benchmark index.
    """
    w = normalised_weights(returns.columns, weights)
    return (returns * w).sum(axis=1).rename("regional_factor")


def leave_one_out_factors(returns: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """For each currency, the regional factor computed from all the *other* currencies."""
    w = normalised_weights(returns.columns, weights)
    factors = {}
    for code in returns.columns:
        others = w.drop(code)
        factors[code] = (returns.drop(columns=code) * (others / others.sum())).sum(axis=1)
    return pd.DataFrame(factors)


def regional_index(factor: pd.Series, base: float = 100.0) -> pd.Series:
    """Cumulative regional benchmark level (base on the day before the first return)."""
    return (np.exp(factor.cumsum()) * base).rename("regional_index")


# ----------------------------------------------------------------------------- regression


def newey_west_cov(design: np.ndarray, resid: np.ndarray, lags: int) -> np.ndarray:
    """Heteroskedasticity and autocorrelation consistent covariance (Bartlett kernel).

    With lags=0 this is White's HC0 estimator.
    """
    xtx_inv = np.linalg.inv(design.T @ design)
    scores = design * resid[:, None]
    middle = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        middle = middle + weight * (gamma + gamma.T)
    return xtx_inv @ middle @ xtx_inv


def default_hac_lags(n: int) -> int:
    """Newey-West rule of thumb: floor(4 * (n / 100) ** (2 / 9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def ols_with_intercept(y: np.ndarray, x: np.ndarray, hac_lags: int | None = None) -> dict[str, float]:
    """Regress y on a constant and x; report coefficients, HAC standard errors and R-squared."""
    n = len(y)
    design = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    sse = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    lags = default_hac_lags(n) if hac_lags is None else hac_lags
    se = np.sqrt(np.diag(newey_west_cov(design, resid, lags)))
    return {
        "n_obs": float(n),
        "alpha": float(coef[0]),
        "beta": float(coef[1]),
        "alpha_se": float(se[0]),
        "beta_se": float(se[1]),
        "r_squared": 1.0 - sse / sst if sst > 0 else float("nan"),
        "resid_std": float(np.sqrt(sse / (n - 2))),
    }


def regional_regressions(
    returns: pd.DataFrame, factors: pd.DataFrame, trading_days: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regress each currency's returns on its leave-one-out regional factor.

    Returns (table, residuals). Residuals are the part of each day's return not explained by
    the regional factor, with the fitted intercept removed.
    """
    rows = []
    residuals = {}
    for code in returns.columns:
        y = returns[code].to_numpy()
        x = factors[code].to_numpy()
        fit = ols_with_intercept(y, x)
        residuals[code] = returns[code] - fit["alpha"] - fit["beta"] * factors[code]
        rows.append(
            {
                "currency": code,
                "n_obs": int(fit["n_obs"]),
                "beta": fit["beta"],
                "beta_se_hac": fit["beta_se"],
                "beta_t": fit["beta"] / fit["beta_se"] if fit["beta_se"] > 0 else float("nan"),
                "alpha_bp_per_day": fit["alpha"] * 1e4,
                "r_squared": fit["r_squared"],
                "total_vol_pct": float(returns[code].std() * np.sqrt(trading_days) * 100),
                "country_specific_vol_pct": fit["resid_std"] * np.sqrt(trading_days) * 100,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(residuals)


# ----------------------------------------------------------------------------- residual episodes

EPISODE_COLUMNS = [
    "currency",
    "start",
    "end",
    "flagged_days",
    "peak_date",
    "peak_abs_z",
    "cumulative_residual_pct",
    "direction",
]


def robust_z_scores(residual: pd.Series) -> pd.Series:
    """Residual divided by a robust scale (1.4826 x median absolute deviation)."""
    centre = residual.median()
    sigma = 1.4826 * (residual - centre).abs().median()
    if not sigma > 0:
        return pd.Series(np.nan, index=residual.index)
    return (residual - centre) / sigma


def residual_episodes(residuals: pd.DataFrame, z_threshold: float, gap_days: int) -> pd.DataFrame:
    """Group days with unusually large country-specific moves into episodes.

    A day is flagged when |robust z| >= z_threshold. Flagged days less than `gap_days`
    calendar days apart form one episode. This is a statistical screen only: it says nothing
    about why a move happened.
    """
    rows = []
    for code in residuals.columns:
        z = robust_z_scores(residuals[code])
        flagged = z[z.abs() >= z_threshold]
        if flagged.empty:
            continue
        group = (flagged.index.to_series().diff().dt.days.fillna(gap_days + 1) > gap_days).cumsum()
        for _, days in flagged.groupby(group.to_numpy()):
            cumulative = residuals[code].loc[days.index].sum()
            peak_date = days.abs().idxmax()
            rows.append(
                {
                    "currency": code,
                    "start": days.index[0].date(),
                    "end": days.index[-1].date(),
                    "flagged_days": len(days),
                    "peak_date": peak_date.date(),
                    "peak_abs_z": float(days.abs().max()),
                    "cumulative_residual_pct": float(np.expm1(cumulative) * 100),
                    "direction": "weaker than region" if cumulative < 0 else "stronger than region",
                }
            )
    return pd.DataFrame(rows, columns=EPISODE_COLUMNS)


# ----------------------------------------------------------------------------- stress windows


def stress_window_tables(
    returns: pd.DataFrame,
    factors: pd.DataFrame,
    regression: pd.DataFrame,
    periods: Sequence[StressPeriod],
    trading_days: int,
    full_sample_corr: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare behaviour inside each stress window.

    Per currency: total move, the part associated with the regional factor (beta x factor)
    and the remainder (country-specific). In log terms regional + country-specific = total;
    as percentages the components compound rather than add. Per window: basket move,
    average pairwise correlation and average volatility.
    """
    betas = regression.set_index("currency")["beta"]
    by_currency, summary = [], []
    for period in periods:
        mask = (returns.index >= pd.Timestamp(period.start)) & (returns.index <= pd.Timestamp(period.end))
        sub = returns.loc[mask]
        if len(sub) < MIN_STRESS_DAYS:
            log.warning("Stress window '%s' has only %d observations; skipped", period.key, len(sub))
            continue
        for code in returns.columns:
            total = float(sub[code].sum())
            regional = float(betas[code] * factors.loc[mask, code].sum())
            by_currency.append(
                {
                    "window_key": period.key,
                    "window": period.label,
                    "currency": code,
                    "n_days": len(sub),
                    "local_change_pct": np.expm1(total) * 100,
                    "regional_factor_pct": np.expm1(float(factors.loc[mask, code].sum())) * 100,
                    "regional_component_pct": np.expm1(regional) * 100,
                    "country_specific_pct": np.expm1(total - regional) * 100,
                    "annualised_vol_pct": float(sub[code].std() * np.sqrt(trading_days) * 100),
                    "worst_day_pct": float(np.expm1(sub[code].min()) * 100),
                }
            )
        corr = mean_pairwise_correlation(sub.corr()) if len(sub) >= MIN_CORR_DAYS else float("nan")
        summary.append(
            {
                "window_key": period.key,
                "window": period.label,
                "start": period.start,
                "end": period.end,
                "n_days": len(sub),
                "average_local_change_pct": float(
                    np.mean([np.expm1(sub[c].sum()) for c in sub.columns]) * 100
                ),
                "mean_pairwise_corr": corr,
                "full_sample_mean_corr": full_sample_corr,
                "average_vol_pct": float((sub.std() * np.sqrt(trading_days) * 100).mean()),
            }
        )
    return pd.DataFrame(by_currency), pd.DataFrame(summary)
