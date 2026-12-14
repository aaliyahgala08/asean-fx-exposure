"""Turn raw long-format downloads into one clean, aligned table of daily rates.

Output convention: a DataFrame indexed by date with one column per currency, each value
being local currency units per 1 USD (a higher number means a weaker local currency).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import CleaningConfig, CurrencySpec

log = logging.getLogger(__name__)


class DataQualityError(RuntimeError):
    """Raised when the cleaned data is too thin to analyse."""


@dataclass
class CleanResult:
    rates: pd.DataFrame  # local per USD, DatetimeIndex, one column per currency
    quality: pd.DataFrame  # one row per currency
    flagged_moves: pd.DataFrame  # unusually large one-day moves (kept in the data)


def to_wide(long: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """Pivot long rows to one column per currency; duplicate dates keep the last value."""
    duplicates = int(long.duplicated(["date", "currency"]).sum())
    if duplicates:
        log.info("Dropped %d duplicate (date, currency) rows (overlapping chunk edges)", duplicates)
    deduped = long.drop_duplicates(["date", "currency"], keep="last")
    wide = deduped.pivot(index="date", columns="currency", values="rate").sort_index()
    wide.columns.name = None
    missing = [code for code in codes if code not in wide.columns]
    if missing:
        raise DataQualityError(f"No data for: {', '.join(missing)}")
    wide.index = pd.DatetimeIndex(wide.index, name="date")
    return wide[codes].astype(float)


def normalise_quotes(wide: pd.DataFrame, specs: tuple[CurrencySpec, ...]) -> pd.DataFrame:
    """Express every series as local currency per USD, inverting any USD-per-local series."""
    out = wide.copy()
    for spec in specs:
        if spec.quote_convention == "usd_per_local":
            out[spec.code] = 1.0 / out[spec.code]
    return out


def drop_invalid(wide: pd.DataFrame) -> pd.DataFrame:
    """Blank out zero, negative and non-finite rates so they cannot enter any calculation."""
    invalid = wide.notna() & (~np.isfinite(wide) | (wide <= 0))  # a plain gap is not an invalid value
    count = int(invalid.to_numpy().sum())
    if count:
        log.warning("Removed %d non-positive or non-finite rates", count)
    return wide.mask(invalid)


def clip_window(wide: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp | None) -> pd.DataFrame:
    """Keep dates inside the requested window (the API also returns the prior-day 'seed' row)."""
    out = wide.loc[wide.index >= start]
    if end is not None:
        out = out.loc[out.index <= end]
    return out


def drop_weekends(wide: pd.DataFrame) -> pd.DataFrame:
    """Remove Saturday/Sunday rows (blended feeds carry values forward over weekends)."""
    return wide.loc[wide.index.day_of_week < 5]


def flag_large_moves(wide: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """List one-day log moves larger than `threshold` in each currency's own series."""
    records = []
    for code in wide.columns:
        series = wide[code].dropna()
        moves = np.log(series).diff()
        for date_, move in moves[moves.abs() > threshold].items():
            records.append(
                {
                    "date": date_,
                    "currency": code,
                    "move_pct": float(np.expm1(move) * 100),
                    "rate": float(series.loc[date_]),
                }
            )
    return pd.DataFrame(records, columns=["date", "currency", "move_pct", "rate"])


def align_calendar(wide: pd.DataFrame, how: str, max_ffill_days: int) -> pd.DataFrame:
    """Put all currencies on one shared set of dates.

    intersection: keep dates where every currency was observed (no synthetic values).
    union_ffill:  keep dates observed by any currency, carrying the last value forward for up
                  to `max_ffill_days` rows. Filled days have zero return by construction.
    """
    if how == "intersection":
        return wide.dropna(how="any")
    if how == "union_ffill":
        return wide.ffill(limit=max_ffill_days).dropna(how="any")
    raise ValueError(f"Unknown calendar '{how}'")


def build_quality_table(
    specs: tuple[CurrencySpec, ...],
    provenance: dict[str, dict],
    in_window: pd.DataFrame,
    aligned: pd.DataFrame,
    flagged: pd.DataFrame,
) -> pd.DataFrame:
    """One row per currency summarising coverage and what the cleaning step changed."""
    rows = []
    for spec in specs:
        code = spec.code
        series = in_window[code].dropna()
        gaps = series.index.to_series().diff().dt.days
        raw_dates = set(series.index)
        final_dates = set(aligned.index)
        info = provenance.get(code, {})
        rows.append(
            {
                "currency": code,
                "country": spec.country,
                "source_used": info.get("provider", spec.provider),
                "fallback_used": bool(info.get("fallback_used", False)),
                "retrieved_at": info.get("retrieved_at"),
                "first_date": series.index.min().date() if len(series) else None,
                "last_date": series.index.max().date() if len(series) else None,
                "observations_raw": int(len(series)),
                "observations_final": int(aligned[code].notna().sum()),
                "dropped_by_calendar": len(raw_dates - final_dates),
                "filled_days": len(final_dates - raw_dates),
                "longest_gap_calendar_days": int(gaps.max()) if gaps.notna().any() else 0,
                "large_moves_flagged": int((flagged["currency"] == code).sum()),
            }
        )
    return pd.DataFrame(rows)


def clean_rates(
    long: pd.DataFrame,
    specs: tuple[CurrencySpec, ...],
    cfg: CleaningConfig,
    start: pd.Timestamp,
    end: pd.Timestamp | None,
    provenance: dict[str, dict] | None = None,
) -> CleanResult:
    """Full cleaning pipeline: pivot, normalise quotes, validate, clip, align."""
    codes = [spec.code for spec in specs]
    wide = to_wide(long, codes)
    wide = normalise_quotes(wide, specs)
    wide = drop_invalid(wide)
    wide = clip_window(wide, start, end)
    wide = drop_weekends(wide)
    empty = [code for code in codes if wide[code].dropna().empty]
    if empty:
        raise DataQualityError(f"No usable observations in the requested window for: {', '.join(empty)}")

    flagged = flag_large_moves(wide, cfg.max_abs_daily_log_move)
    if len(flagged):
        log.warning(
            "%d one-day moves exceed %.0f%%; kept but listed in the quality table",
            len(flagged),
            cfg.max_abs_daily_log_move * 100,
        )

    aligned = align_calendar(wide, cfg.calendar, cfg.max_ffill_days)
    if len(aligned) < cfg.min_observations:
        raise DataQualityError(
            f"Only {len(aligned)} aligned observations after cleaning (minimum {cfg.min_observations}). "
            "Check the date range, provider coverage and calendar setting."
        )
    aligned.index.name = "date"
    quality = build_quality_table(specs, provenance or {}, wide, aligned, flagged)
    return CleanResult(rates=aligned, quality=quality, flagged_moves=flagged)
