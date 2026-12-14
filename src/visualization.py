"""Charts in a restrained financial-research style, saved as high-resolution PNGs.

Palette: off-white surface, charcoal text, navy and muted green for the main series, and a
six-color identity set for the currencies. The identity set was checked with a palette
validator (lightness band, chroma floor, color-blind separation of neighboring series,
contrast on the surface). Color follows the currency, never its rank. Every chart carries a
title, a subtitle that states units and dates, axis labels and a source line.
"""

from __future__ import annotations

import logging
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.layout_engine import ConstrainedLayoutEngine  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from src.config import StressPeriod  # noqa: E402

if TYPE_CHECKING:
    from src.config import Config
    from src.pipeline import PipelineResults

log = logging.getLogger(__name__)

SURFACE = "#F7F5F0"
INK = "#2B3138"  # charcoal text
MUTED = "#6B7075"  # secondary text
GRID = "#E1DDD2"
BAND = "#ECE8DD"  # stress-window shading
NAVY = "#1B3A6B"
GREEN = "#4F7F5E"
BRICK = "#B8354A"

# Identity colors, assigned by currency (validated as a set on SURFACE).
CURRENCY_COLORS = {
    "IDR": "#1F5FA8",
    "MYR": "#C97B0E",
    "PHP": "#1E9E8A",
    "SGD": "#B8354A",
    "THB": "#7A5BC0",
    "VND": "#6B8E23",
}
EXTRA_COLORS = ["#1F5FA8", "#C97B0E", "#1E9E8A", "#B8354A", "#7A5BC0", "#6B8E23"]
SHOCK_RAMP = ["#8FA9CF", "#4F79B0", "#1B3A6B"]  # light to dark, one hue

FIG_SIZE = (11.0, 6.4)


def _pick_font() -> str:
    for name in ("Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "DejaVu Sans"


def _style() -> Any:
    return {
        "font.family": [_pick_font(), "DejaVu Sans"],  # DejaVu ships with matplotlib (Greek glyphs)
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.facecolor": SURFACE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.solid_capstyle": "round",
    }


def colors_for(codes: Sequence[str]) -> dict[str, str]:
    """Stable color per currency; unknown codes take unused palette colors in order."""
    assigned = {code: CURRENCY_COLORS[code] for code in codes if code in CURRENCY_COLORS}
    spare = [c for c in EXTRA_COLORS if c not in assigned.values()] or EXTRA_COLORS
    for i, code in enumerate(c for c in codes if c not in assigned):
        assigned[code] = spare[i % len(spare)]
    if len(codes) > len(EXTRA_COLORS):
        log.warning("More than %d currencies: chart colors repeat; check legibility.", len(EXTRA_COLORS))
    return assigned


def source_note(quality: pd.DataFrame) -> str:
    """Source line built from the providers actually used, so it can never drift from the data."""
    names = {
        "ECB": "ECB euro reference rates",
        "MAS": "Monetary Authority of Singapore",
        "BLEND": "blended central-bank feed",
    }
    parts = []
    for provider, group in quality.groupby("source_used", sort=False):
        parts.append(f"{names.get(provider, provider)}: {', '.join(group['currency'])}")
    last = max(quality["last_date"])
    return f"Source: Frankfurter API ({'; '.join(parts)}). Data to {last}. Analysis: asean-fx-exposure."


# ----------------------------------------------------------------------------- helpers


def _frame(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    source: str,
    legend: tuple[list[Any], list[str], int] | None = None,
) -> None:
    """Title, subtitle, optional legend row and source line, laid out in inches so nothing collides."""
    width, height = fig.get_size_inches()
    subtitle = textwrap.fill(subtitle, width=int(width * 13.0))
    source = textwrap.fill(source, width=int(width * 15.0))
    n_sub, n_src = subtitle.count("\n") + 1, source.count("\n") + 1
    left = 0.15 / width
    fig.text(left, 1 - 0.14 / height, title, fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(
        left, 1 - 0.58 / height, subtitle, fontsize=9.5, color=MUTED, ha="left", va="top", linespacing=1.3
    )
    fig.text(left, 0.12 / height, source, fontsize=8, color=MUTED, ha="left", va="bottom", linespacing=1.3)
    subtitle_bottom = 0.58 + 0.19 * n_sub
    content_top = subtitle_bottom + 0.1
    if legend is not None:
        handles, labels, ncol = legend
        fig.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(left - 0.004, 1 - (subtitle_bottom + 0.06) / height),
            ncol=ncol,
            columnspacing=1.6,
            handlelength=1.6,
            borderaxespad=0.0,
        )
        content_top += 0.36
    bottom = 0.12 + 0.15 * n_src + 0.1
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(rect=(0.0, bottom / height, 1.0, 1 - (content_top + bottom) / height))


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=4)


def _shade_stress(
    ax: plt.Axes, periods: Sequence[StressPeriod], index: pd.DatetimeIndex, label: bool = True
) -> None:
    """Light bands behind the data for each stress window that falls inside the sample."""
    lo, hi = index[0], index[-1]
    span = (hi - lo).days
    for period in periods:
        start, end = pd.Timestamp(period.start), pd.Timestamp(period.end)
        if end < lo or start > hi:
            continue
        ax.axvspan(start, end, color=BAND, zorder=0, linewidth=0)
        if label:
            short = period.label.split(" (")[0]
            near_right = (start - lo).days > 0.85 * span
            ax.annotate(
                short,
                xy=(end if near_right else start, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(-3 if near_right else 3, -4),
                textcoords="offset points",
                ha="right" if near_right else "left",
                va="top",
                fontsize=7.5,
                color=MUTED,
                rotation=0,
            )


def _series_legend(
    codes: Sequence[str], colors: dict[str, str], countries: dict[str, str]
) -> tuple[list[Any], list[str], int]:
    handles = [Line2D([0], [0], color=colors[c], lw=2.2) for c in codes]
    labels = [f"{c} ({countries.get(c, c)})" for c in codes]
    return handles, labels, len(codes)


def _save(fig: plt.Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- charts


def plot_indexed_performance(
    indexed: pd.DataFrame,
    periods: Sequence[StressPeriod],
    countries: dict[str, str],
    source: str,
    path: Path,
    dpi: int,
) -> Path:
    colors = colors_for(list(indexed.columns))
    with plt.rc_context(_style()):
        fig, ax = plt.subplots(figsize=FIG_SIZE, layout="constrained")
        _shade_stress(ax, periods, indexed.index)
        for code in indexed.columns:
            ax.plot(indexed.index, indexed[code], color=colors[code], lw=1.6, solid_joinstyle="round")
        ax.axhline(100, color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.set_ylabel("USD value of 1 unit of local currency (index, first day = 100)")
        ax.set_xlabel("Date")
        ax.margins(x=0.005)
        _clean_axes(ax)
        ax.grid(axis="x", visible=False)
        _frame(
            fig,
            "Southeast Asian currencies against the US dollar",
            f"USD value of each currency rebased to 100 on {indexed.index[0]:%d %b %Y}. "
            "Below 100 = weaker than at the start; the dashed line marks 100; shaded bands are stress windows.",
            source,
            legend=_series_legend(list(indexed.columns), colors, countries),
        )
        return _save(fig, path, dpi)


def plot_rolling_volatility(
    vol: pd.DataFrame,
    window: int,
    periods: Sequence[StressPeriod],
    countries: dict[str, str],
    source: str,
    path: Path,
    dpi: int,
) -> Path:
    colors = colors_for(list(vol.columns))
    vol = vol.dropna(how="all")
    with plt.rc_context(_style()):
        fig, ax = plt.subplots(figsize=FIG_SIZE, layout="constrained")
        _shade_stress(ax, periods, vol.index)
        for code in vol.columns:
            ax.plot(vol.index, vol[code], color=colors[code], lw=1.5)
        ax.set_ylabel(f"Annualized volatility, % ({window}-day rolling)")
        ax.set_xlabel("Date")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.margins(x=0.005)
        _clean_axes(ax)
        ax.grid(axis="x", visible=False)
        _frame(
            fig,
            "How volatile is each currency?",
            f"Standard deviation of daily log returns over a {window}-day window, annualized with "
            "252 trading days. Higher = larger day-to-day swings against the dollar.",
            source,
            legend=_series_legend(list(vol.columns), colors, countries),
        )
        return _save(fig, path, dpi)


def plot_correlation_heatmap(
    corr: pd.DataFrame, n_obs: int, first: str, last: str, source: str, path: Path, dpi: int
) -> Path:
    cmap = LinearSegmentedColormap.from_list("navy", [SURFACE, "#B9C7DC", "#5A82B8", NAVY])
    values = corr.to_numpy()[1:, :-1]  # strict lower triangle: the diagonal is always 1
    rows, cols = list(corr.index[1:]), list(corr.columns[:-1])
    m = len(rows)
    mask = np.triu(np.ones((m, m), dtype=bool), k=1)
    lowest = min(0.0, float(np.floor(np.nanmin(values[~mask]) * 10) / 10))
    highest = 1.0
    with plt.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(9.4, 6.6), layout="constrained")
        shown = np.ma.array(values, mask=mask)
        image = ax.imshow(shown, cmap=cmap, vmin=lowest, vmax=highest)
        ax.set_xticks(range(m), labels=cols)
        ax.set_yticks(range(m), labels=rows)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, labelsize=10)
        for i in range(m):
            for j in range(i + 1):
                value = values[i, j]
                dark = (value - lowest) / (highest - lowest) > 0.55
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    color="white" if dark else INK,
                )
        ax.set_xticks(np.arange(-0.5, m, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, m, 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2.0)
        ax.tick_params(which="minor", length=0)
        bar = fig.colorbar(image, ax=ax, shrink=0.8, pad=0.02)
        bar.set_label("Pearson correlation of daily returns", color=MUTED)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=9)
        ax.set_xlabel("Currency")
        ax.set_ylabel("Currency")
        _frame(
            fig,
            "Do the currencies move together?",
            f"Correlation of daily log returns against the USD, {first} to {last} ({n_obs:,} days). "
            "1 = move in lockstep, 0 = unrelated. Each pair is shown once.",
            source,
        )
        return _save(fig, path, dpi)


def plot_regional_vs_country(
    returns: pd.DataFrame,
    factors: pd.DataFrame,
    regression: pd.DataFrame,
    countries: dict[str, str],
    source: str,
    path: Path,
    dpi: int,
) -> Path:
    stats = regression.set_index("currency")
    codes = list(returns.columns)
    cols = 3
    rows = int(np.ceil(len(codes) / cols))
    actual = (np.exp(returns.cumsum()) - 1) * 100
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(
            rows, cols, figsize=(11.0, 3.0 * rows + 1.4), sharex=True, sharey=True, layout="constrained"
        )
        flat = np.atleast_1d(axes).ravel()
        for ax, code in zip(flat, codes, strict=False):
            implied = (np.exp((stats.loc[code, "beta"] * factors[code]).cumsum()) - 1) * 100
            ax.fill_between(actual.index, actual[code], implied, color="#CFCABB", alpha=0.6, linewidth=0)
            ax.plot(implied.index, implied, color=GREEN, lw=1.4)
            ax.plot(actual.index, actual[code], color=NAVY, lw=1.4)
            ax.axhline(0, color=MUTED, lw=1.0, ls=(0, (6, 4)), zorder=1)
            ax.set_title(
                f"{code} ({countries.get(code, code)})   β {stats.loc[code, 'beta']:.2f}   R² {stats.loc[code, 'r_squared']:.2f}",
                loc="left",
                fontsize=9.5,
                color=INK,
            )
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
            _clean_axes(ax)
        for ax in flat[len(codes) :]:
            ax.set_visible(False)
        for ax in np.atleast_2d(axes)[:, 0]:
            ax.set_ylabel("Cumulative change in USD value")
        for ax in np.atleast_2d(axes)[-1, :]:
            ax.set_xlabel("Date")
        handles = [
            Line2D([0], [0], color=NAVY, lw=2.0),
            Line2D([0], [0], color=GREEN, lw=2.0),
            Patch(facecolor="#CFCABB", alpha=0.6),
        ]
        legend = (
            handles,
            [
                "Actual",
                f"Implied by the other {len(codes) - 1} currencies (β × regional factor)",
                "Gap = country-specific",
            ],
            3,
        )
        _frame(
            fig,
            "Regional versus country-specific currency moves",
            "Cumulative change in each currency's USD value since the first date. Same axis in every panel. "
            "β and R² come from regressing daily returns on a leave-one-out regional factor (weighted average of the other currencies, equal weights by default).",
            source,
            legend=legend,
        )
        return _save(fig, path, dpi)


def plot_budget_deviation(
    annual: pd.DataFrame,
    schedule: pd.DataFrame,
    uncertainty: pd.DataFrame,
    usd_per_year: float,
    source: str,
    path: Path,
    dpi: int,
) -> Path:
    valid_annual = annual[annual["budget_valid"]]
    order = list(uncertainty["currency"])  # most uncertain first
    pivot = valid_annual.pivot(index="currency", columns="year", values="variance_pct").reindex(order)
    valid = schedule[schedule["budget_valid"]]
    dist = (
        valid.groupby("currency")["deviation_pct"]
        .agg(lo="min", hi="max", p05=lambda s: s.quantile(0.05), p95=lambda s: s.quantile(0.95), med="median")
        .reindex(order)
    )
    limit = float(np.nanmax(np.abs(pivot.to_numpy()))) or 1.0
    cmap = LinearSegmentedColormap.from_list("navy_brick", [NAVY, "#7E98C2", SURFACE, "#D9928C", BRICK])
    with plt.rc_context(_style()):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(11.5, 5.6), gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained"
        )
        image = left.imshow(pivot.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        left.set_xticks(range(pivot.shape[1]), labels=[str(y) for y in pivot.columns])
        left.set_yticks(range(pivot.shape[0]), labels=list(pivot.index))
        left.grid(False)
        for spine in left.spines.values():
            spine.set_visible(False)
        left.tick_params(length=0)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                value = pivot.iat[i, j]
                if np.isnan(value):
                    continue
                strong = abs(value) / limit > 0.6
                left.text(
                    j,
                    i,
                    f"{value:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0"),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if strong else INK,
                )
        left.set_xticks(np.arange(-0.5, pivot.shape[1], 1), minor=True)
        left.set_yticks(np.arange(-0.5, pivot.shape[0], 1), minor=True)
        left.grid(which="minor", color=SURFACE, linewidth=2.0)
        left.tick_params(which="minor", length=0)
        left.set_title("Annual cost variance vs budget, %", loc="left", fontsize=10, color=INK)
        left.set_xlabel("Budget year")
        left.set_ylabel("Market (most uncertain first)")
        bar = fig.colorbar(image, ax=left, shrink=0.8, pad=0.02, location="bottom")
        bar.set_label("Blue = cheaper than budget, red = costs more local currency than budget", color=MUTED)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=8)

        y = np.arange(len(order))
        right.hlines(y, dist["lo"], dist["hi"], color=MUTED, lw=1.2, zorder=2)
        right.hlines(y, dist["p05"], dist["p95"], color=NAVY, lw=6, zorder=3, capstyle="round")
        right.scatter(dist["med"], y, s=46, color=SURFACE, edgecolor=NAVY, linewidth=1.6, zorder=4)
        right.axvline(0, color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=1)
        right.set_yticks(y, labels=order)
        right.invert_yaxis()
        right.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        right.set_xlabel("Monthly deviation from the year's budget rate")
        right.set_title("Spread of monthly deviations, %", loc="left", fontsize=10, color=INK)
        _clean_axes(right)
        right.grid(axis="y", visible=False)
        right.legend(
            handles=[
                Line2D([0], [0], color=MUTED, lw=1.5),
                Line2D([0], [0], color=NAVY, lw=6, solid_capstyle="round"),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=SURFACE,
                    markeredgecolor=NAVY,
                    markersize=7,
                ),
            ],
            labels=["Min to max", "5th to 95th percentile", "Median"],
            loc="lower right",
            fontsize=8,
        )
        _frame(
            fig,
            "How far did procurement costs drift from budget?",
            f"Hypothetical firm owing ${usd_per_year / 1e6:,.0f}M a year per market, paid in equal installments and budgeted at the "
            "year's first rate. Cost deviation = rate paid / budget rate - 1, so a positive number means a stronger dollar.",
            source,
        )
        return _save(fig, path, dpi)


def plot_stress_scenarios(
    scenarios: pd.DataFrame,
    order: Sequence[str],
    countries: dict[str, str],
    source: str,
    path: Path,
    dpi: int,
) -> Path:
    shocks = sorted(scenarios["shock_pct"].unique())
    ramp = SHOCK_RAMP if len(shocks) == 3 else [SHOCK_RAMP[min(i, 2)] for i in range(len(shocks))]
    x = np.arange(len(order))
    width = 0.8 / len(shocks)
    with plt.rc_context(_style()):
        fig, ax = plt.subplots(figsize=FIG_SIZE, layout="constrained")
        for k, shock in enumerate(shocks):
            part = scenarios[scenarios["shock_pct"] == shock].set_index("currency").reindex(order)
            ax.bar(
                x + (k - (len(shocks) - 1) / 2) * width,
                part["scenario_vs_budget_pct"],
                width=width - 0.04,
                color=ramp[k],
                zorder=3,
            )
        worst = (
            scenarios.drop_duplicates("currency")
            .set_index("currency")
            .reindex(order)["history_worst_overrun_pct"]
        )
        ax.scatter(
            x,
            worst,
            marker="D",
            s=46,
            color=SURFACE,
            edgecolor=BRICK,
            linewidth=1.8,
            zorder=5,
        )
        ax.axhline(0, color=MUTED, lw=1.2, zorder=4)
        ax.set_xticks(x, labels=[f"{c}\n{countries.get(c, c)}" for c in order])
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_ylabel("Cost vs current-year budget, % (positive = over budget)")
        _clean_axes(ax)
        ax.grid(axis="x", visible=False)
        ref = scenarios["reference_date"].iloc[0]
        shock_text = ", ".join(f"{s:g}%" for s in shocks[:-1]) + (
            f" or {shocks[-1]:g}%" if len(shocks) > 1 else f"{shocks[0]:g}%"
        )
        legend = (
            [Patch(facecolor=ramp[k]) for k in range(len(shocks))]
            + [
                Line2D(
                    [0],
                    [0],
                    marker="D",
                    color="none",
                    markerfacecolor=SURFACE,
                    markeredgecolor=BRICK,
                    markeredgewidth=1.8,
                    markersize=7,
                )
            ],
            [f"+{s:g}% hypothetical rise in the dollar" for s in shocks]
            + ["Worst historical monthly overrun"],
            len(shocks) + 1,
        )
        _frame(
            fig,
            "Hypothetical further dollar strength",
            f"Bars (hypothetical): cost versus the current-year budget if the local-currency price of the dollar, as of {ref}, "
            f"rose a further {shock_text}. Diamonds (historical): the worst monthly overrun in the sample. Scenarios are not forecasts.",
            source,
            legend=legend,
        )
        return _save(fig, path, dpi)


# ----------------------------------------------------------------------------- driver

FIGURE_FILES = {
    "indexed": "01_indexed_performance.png",
    "volatility": "02_rolling_volatility.png",
    "correlation": "03_correlation_heatmap.png",
    "regional": "04_regional_vs_country_specific.png",
    "budget": "05_procurement_budget_deviation.png",
    "scenarios": "06_fx_stress_scenarios.png",
}


def make_all_figures(results: PipelineResults, cfg: Config) -> list[Path]:
    """Draw every chart into cfg.output.figures_dir and return the file paths."""
    out = cfg.output.figures_dir
    dpi = cfg.output.figure_dpi
    countries = {spec.code: spec.country for spec in cfg.data.currencies}
    source = source_note(results.quality)
    rates = results.rates
    first, last = f"{rates.index[0]:%d %b %Y}", f"{rates.index[-1]:%d %b %Y}"
    periods = cfg.stress_periods
    uncertainty = results.uncertainty
    return [
        plot_indexed_performance(
            results.indexed, periods, countries, source, out / FIGURE_FILES["indexed"], dpi
        ),
        plot_rolling_volatility(
            results.volatility,
            cfg.analysis.volatility_window,
            periods,
            countries,
            source,
            out / FIGURE_FILES["volatility"],
            dpi,
        ),
        plot_correlation_heatmap(
            results.correlation,
            len(results.returns),
            first,
            last,
            source,
            out / FIGURE_FILES["correlation"],
            dpi,
        ),
        plot_regional_vs_country(
            results.returns,
            results.loo_factors,
            results.regression,
            countries,
            source,
            out / FIGURE_FILES["regional"],
            dpi,
        ),
        plot_budget_deviation(
            results.annual,
            results.schedule,
            uncertainty,
            cfg.exposure.annual_usd_procurement,
            source,
            out / FIGURE_FILES["budget"],
            dpi,
        ),
        plot_stress_scenarios(
            results.scenarios,
            list(uncertainty["currency"]),
            countries,
            source,
            out / FIGURE_FILES["scenarios"],
            dpi,
        ),
    ]
