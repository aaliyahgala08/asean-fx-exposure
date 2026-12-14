"""Procurement-cost exposure of a hypothetical company.

Assumptions (every one is configurable in config.yaml)
- Revenue is in local currency; procurement is invoiced in US dollars.
- Each market owes `annual_usd_procurement` USD per year, in equal installments
  (monthly by default), converted to local currency at the rate observed on the payment date.
- The annual budget for each calendar year is set at the first rate observed in that year.
- Nothing is hedged and prices do not adjust, so the whole FX move passes into local cost.

All cross-market comparisons use percentages, never nominal local-currency amounts, because
a rupiah and a ringgit amount are not comparable. Columns ending in `_lcu` are local
currency units and are only meaningful within one market.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ExposureConfig


def payment_dates(index: pd.DatetimeIndex, installments_per_year: int, timing: str) -> pd.DatetimeIndex:
    """Observed dates on which installments fall (first or last business day of each month)."""
    step = 12 // installments_per_year
    frame = pd.DataFrame({"date": index, "year": index.year, "month": index.month})
    frame = frame[frame["month"].isin(range(1, 13, step))]
    grouped = frame.groupby(["year", "month"])["date"]
    chosen = grouped.first() if timing == "first" else grouped.last()
    return pd.DatetimeIndex(chosen.sort_values().to_numpy())


def budget_rates(series: pd.Series) -> pd.DataFrame:
    """First observed rate of each calendar year, and whether it falls in January.

    A year whose first observation is not in January (the sample starts mid-year) has no
    valid beginning-of-year budget and is excluded from deviation statistics.
    """
    dates = series.index.to_series()
    first_date = dates.groupby(series.index.year).first()
    out = pd.DataFrame(
        {
            "budget_rate": series.groupby(series.index.year).first(),
            "budget_date": first_date,
        }
    )
    out["budget_valid"] = pd.DatetimeIndex(out["budget_date"]).month == 1
    return out


def procurement_schedule(rates: pd.DataFrame, countries: dict[str, str], cfg: ExposureConfig) -> pd.DataFrame:
    """One row per currency and installment: local cost and deviation from the annual budget."""
    installment_usd = cfg.annual_usd_procurement / cfg.installments_per_year
    dates = payment_dates(rates.index, cfg.installments_per_year, cfg.payment_timing)
    frames = []
    for code in rates.columns:
        budgets = budget_rates(rates[code])
        paid = rates[code].loc[dates]
        year = paid.index.year
        budget_rate = budgets["budget_rate"].reindex(year).to_numpy()
        frame = pd.DataFrame(
            {
                "currency": code,
                "country": countries.get(code, code),
                "year": year,
                "payment_date": paid.index,
                "rate_lcu_per_usd": paid.to_numpy(),
                "installment_usd": installment_usd,
                "cost_lcu": installment_usd * paid.to_numpy(),
                "budget_rate_lcu_per_usd": budget_rate,
                "budget_cost_lcu": installment_usd * budget_rate,
                "deviation_pct": (paid.to_numpy() / budget_rate - 1) * 100,
                "budget_valid": budgets["budget_valid"].reindex(year).to_numpy(),
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def annual_summary(schedule: pd.DataFrame, cfg: ExposureConfig) -> pd.DataFrame:
    """Per currency and year: budget versus actual local cost over the installments paid."""
    rows = []
    for (code, year), group in schedule.groupby(["currency", "year"]):
        actual = float(group["cost_lcu"].sum())
        budget = float(group["budget_cost_lcu"].sum())
        rows.append(
            {
                "currency": code,
                "country": group["country"].iloc[0],
                "year": int(year),
                "installments_paid": len(group),
                "complete_year": len(group) == cfg.installments_per_year,
                "budget_valid": bool(group["budget_valid"].iloc[0]),
                "budget_rate_lcu_per_usd": float(group["budget_rate_lcu_per_usd"].iloc[0]),
                "average_payment_rate_lcu_per_usd": float(group["rate_lcu_per_usd"].mean()),
                "budget_cost_lcu": budget,
                "actual_cost_lcu": actual,
                "variance_pct": (actual / budget - 1) * 100,
                "worst_installment_deviation_pct": float(group["deviation_pct"].max()),
            }
        )
    return pd.DataFrame(rows)


def budget_uncertainty(schedule: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    """Dispersion of budget deviations per market, ranked from most to least uncertain."""
    valid = schedule[schedule["budget_valid"]]
    valid_years = annual[annual["budget_valid"]]
    rows = []
    for code, group in valid.groupby("currency"):
        dev = group["deviation_pct"]
        years = valid_years[valid_years["currency"] == code]["variance_pct"]
        rows.append(
            {
                "currency": code,
                "country": group["country"].iloc[0],
                "installments": len(dev),
                "std_deviation_pct": float(dev.std()),
                "mean_abs_deviation_pct": float(dev.abs().mean()),
                "p95_abs_deviation_pct": float(dev.abs().quantile(0.95)),
                "worst_overrun_pct": float(dev.max()),
                "worst_underrun_pct": float(dev.min()),
                "mean_abs_annual_variance_pct": float(years.abs().mean()) if len(years) else float("nan"),
                "worst_annual_variance_pct": float(years.max()) if len(years) else float("nan"),
            }
        )
    table = pd.DataFrame(rows).sort_values("std_deviation_pct", ascending=False).reset_index(drop=True)
    table.insert(0, "rank_by_std", np.arange(1, len(table) + 1))
    return table


def shock_scenarios(rates: pd.DataFrame, schedule: pd.DataFrame, cfg: ExposureConfig) -> pd.DataFrame:
    """Hypothetical extra rises in the local-currency price of the dollar.

    These are scenarios, not forecasts. Each shock is applied to the latest observed rate and
    set against (a) the budget rate of the latest calendar year and (b) how often the market
    has actually seen budget overruns that large in the historical sample.
    """
    latest_date = rates.index[-1]
    valid = schedule[schedule["budget_valid"]]
    rows = []
    for code in rates.columns:
        reference = float(rates[code].iloc[-1])
        year_rates = rates[code].loc[rates.index.year == latest_date.year]
        budget_ok = year_rates.index[0].month == 1
        budget = float(year_rates.iloc[0]) if budget_ok else float("nan")
        history = valid.loc[valid["currency"] == code, "deviation_pct"]
        for shock in cfg.shocks:
            scenario_rate = reference * (1 + shock)
            rows.append(
                {
                    "currency": code,
                    "shock_pct": shock * 100,
                    "reference_date": latest_date.date(),
                    "reference_rate_lcu_per_usd": reference,
                    "scenario_rate_lcu_per_usd": scenario_rate,
                    "annual_cost_at_reference_lcu": cfg.annual_usd_procurement * reference,
                    "annual_cost_in_scenario_lcu": cfg.annual_usd_procurement * scenario_rate,
                    "budget_rate_latest_year": budget,
                    "reference_vs_budget_pct": (reference / budget - 1) * 100,
                    "scenario_vs_budget_pct": (scenario_rate / budget - 1) * 100,
                    "history_share_installments_ge_shock_pct": float((history >= shock * 100).mean() * 100)
                    if len(history)
                    else float("nan"),
                    "history_worst_overrun_pct": float(history.max()) if len(history) else float("nan"),
                }
            )
    return pd.DataFrame(rows)
