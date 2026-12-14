"""Write research/findings.md and the README findings block from computed results.

Every number in the generated text is produced by the run that writes it. The fixed text only
describes method, caveats and open hypotheses; it never asserts a cause for something the data
show. Stress-window context comes from the sources cited in config.yaml.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from src import analysis
from src.config import Config

if TYPE_CHECKING:
    from src.pipeline import PipelineResults

log = logging.getLogger(__name__)

README_START = "<!-- FINDINGS:START -->"
README_END = "<!-- FINDINGS:END -->"


@dataclass
class Findings:
    markdown: str
    headlines: list[str]


# ----------------------------------------------------------------------------- formatting


def pct(value: float, digits: int = 1, signed: bool = True) -> str:
    """Format a percentage figure, e.g. +3.4% (the value is already in percent)."""
    if round(value, digits) == 0:
        value = 0.0  # avoid "-0.0%"
        return f"{value:.{digits}f}%"
    return f"{value:+.{digits}f}%" if signed else f"{value:.{digits}f}%"


def fmt_rate(value: float) -> str:
    """Exchange-rate level with sensible precision (IDR in thousands, SGD to three places)."""
    if value >= 1000:
        return f"{value:,.0f}"
    if value >= 10:
        return f"{value:,.2f}"
    return f"{value:,.3f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a GitHub-flavored markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _name(code: str, countries: dict[str, str]) -> str:
    return f"{code} ({countries.get(code, code)})"


def _day(value: object) -> str:
    return pd.Timestamp(value).strftime("%d %b %Y")


# ----------------------------------------------------------------------------- findings


def finding_dollar(results: PipelineResults, countries: dict[str, str]) -> tuple[str, str]:
    perf = results.performance.sort_values("usd_change_pct", ascending=False).reset_index(drop=True)
    first, last = _day(results.rates.index[0]), _day(results.rates.index[-1])
    n_up = int((perf["usd_change_pct"] > 0).sum())
    top, bottom = perf.iloc[0], perf.iloc[-1]
    dd = results.drawdowns.iloc[0]
    recovery = (
        f"recovered by {_day(dd['recovery_date'])}"
        if pd.notna(dd["recovery_date"])
        else f"not recovered by {last}"
    )
    headline = (
        f"**Change in each currency against the dollar, {first} to {last}.** The dollar rose against {n_up} of {len(perf)} "
        f"currencies, from {pct(bottom['usd_change_pct'])} against {_name(bottom['currency'], countries)} to "
        f"{pct(top['usd_change_pct'])} against {_name(top['currency'], countries)} (change in local currency units per USD). "
        f"The deepest fall of a currency from a previous peak was {_name(dd['currency'], countries)} at "
        f"{pct(dd['max_drawdown_pct'])} ({_day(dd['peak_date'])} to {_day(dd['trough_date'])}, {recovery})."
    )
    rows = [
        [
            _name(r["currency"], countries),
            fmt_rate(r["rate_start"]),
            fmt_rate(r["rate_end"]),
            pct(r["usd_change_pct"]),
            f"{r['annualised_vol_pct']:.1f}%",
            pct(r["max_drawdown_pct"]),
        ]
        for _, r in perf.iterrows()
    ]
    detail = md_table(
        [
            "Currency",
            "Per USD, start",
            "Per USD, end",
            "USD change vs local",
            "Annualized volatility",
            "Max drawdown of local currency",
        ],
        rows,
    )
    return headline, detail


def finding_regional(results: PipelineResults, cfg: Config, countries: dict[str, str]) -> tuple[str, str]:
    reg = results.regression.set_index("currency")
    corr = results.correlation
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.columns) for b in corr.columns[i + 1 :]]
    hi, lo = max(pairs, key=lambda p: p[2]), min(pairs, key=lambda p: p[2])
    best, worst = reg["r_squared"].idxmax(), reg["r_squared"].idxmin()
    mean_r2 = float(reg["r_squared"].mean())
    headline = (
        f"**On average {mean_r2 * 100:.0f}% of a currency's daily variance is shared with its neighbors; "
        f"{(1 - mean_r2) * 100:.0f}% is country-specific.** The leave-one-out regional factor explains "
        f"{reg.loc[worst, 'r_squared'] * 100:.0f}% for {_name(worst, countries)} up to "
        f"{reg.loc[best, 'r_squared'] * 100:.0f}% for {_name(best, countries)}. The average pairwise correlation of daily returns is "
        f"{results.mean_correlation:.2f} (highest {hi[0]}-{hi[1]} at {hi[2]:.2f}, lowest {lo[0]}-{lo[1]} at {lo[2]:.2f})."
    )
    rows = [
        [
            _name(code, countries),
            f"{r['beta']:.2f}",
            f"{r['beta_se_hac']:.2f}",
            f"{r['r_squared']:.2f}",
            f"{r['total_vol_pct']:.1f}%",
            f"{r['country_specific_vol_pct']:.1f}%",
        ]
        for code, r in reg.iterrows()
    ]
    table = md_table(
        [
            "Currency",
            "Beta to regional factor",
            "HAC s.e.",
            "R-squared",
            "Total volatility",
            "Country-specific volatility",
        ],
        rows,
    )
    episodes = results.episodes
    if episodes.empty:
        ep_text = f"No country-specific episodes reached the screening threshold (|robust z| >= {cfg.analysis.residual_z_threshold:g})."
    else:
        top = episodes.reindex(
            episodes["cumulative_residual_pct"].abs().sort_values(ascending=False).index
        ).head(5)
        ep_rows = [
            [
                _name(r["currency"], countries),
                f"{_day(r['start'])}" + ("" if r["start"] == r["end"] else f" to {_day(r['end'])}"),
                str(int(r["flagged_days"])),
                f"{r['peak_abs_z']:.1f}",
                pct(r["cumulative_residual_pct"]),
                r["direction"],
            ]
            for _, r in top.iterrows()
        ]
        ep_text = (
            f"{len(episodes)} country-specific episodes were flagged (|robust z| >= {cfg.analysis.residual_z_threshold:g}; days within "
            f"{cfg.analysis.episode_gap_days} calendar days are grouped). The five largest by cumulative residual move:\n\n"
            + md_table(
                ["Currency", "Dates", "Flagged days", "Peak |z|", "Cumulative residual", "Direction"], ep_rows
            )
            + "\n\nThese are statistical flags only. This report does not attribute them to any cause."
        )
    horizon = cfg.analysis.robustness_horizon_days
    daily_each = analysis.mean_correlation_with_others(results.correlation)
    long_each = analysis.mean_correlation_with_others(results.horizon_correlation)
    long_mean = analysis.mean_pairwise_correlation(results.horizon_correlation)
    n_long = len(results.rates.iloc[::horizon]) - 1
    robust_rows = [
        [_name(c, countries), f"{daily_each[c]:.2f}", f"{long_each[c]:.2f}"] for c in daily_each.index
    ]
    robust_text = (
        f"**Robustness to timing.** The average pairwise correlation is {long_mean:.2f} using non-overlapping {horizon}-day returns "
        f"({n_long:,} observations), against {results.mean_correlation:.2f} using daily returns. Average correlation of each currency "
        f"with the other {len(daily_each) - 1} currencies:\n\n"
        + md_table(["Currency", "Daily", f"{horizon}-day"], robust_rows)
        + "\n\nSeries struck at different times of day look less correlated at a daily horizon than they are, and longer horizons "
        "dilute that effect, so a higher value at the longer horizon is what timing differences would produce. It does not prove they are "
        "the cause, and with far fewer observations the longer-horizon estimates are noisier."
    )
    return headline, f"{table}\n\n{robust_text}\n\n{ep_text}"


def finding_stress(results: PipelineResults, countries: dict[str, str]) -> tuple[str, str]:
    summary, by_ccy = results.stress_summary, results.stress_by_currency
    if summary.empty:
        return "**No stress window overlaps the sample**, so no stress comparison was computed.", ""
    worst = summary.loc[summary["average_local_change_pct"].idxmin()]
    comparable = summary.dropna(subset=["mean_pairwise_corr"])
    higher = int((comparable["mean_pairwise_corr"] > comparable["full_sample_mean_corr"]).sum())
    headline = (
        f"**The lowest average change in USD value across the currencies was in '{worst['window']}'** "
        f"({pct(worst['average_local_change_pct'])} over {int(worst['n_days'])} trading days). "
        f"Average pairwise correlation was above its full-sample level in {higher} of {len(comparable)} windows with enough days to estimate it."
    )
    blocks = []
    for _, window in summary.iterrows():
        part = by_ccy[by_ccy["window_key"] == window["window_key"]]
        rows = [
            [
                _name(r["currency"], countries),
                pct(r["local_change_pct"]),
                pct(r["regional_component_pct"]),
                pct(r["country_specific_pct"]),
                f"{r['annualised_vol_pct']:.1f}%",
                pct(r["worst_day_pct"]),
            ]
            for _, r in part.iterrows()
        ]
        corr_text = (
            "n/a (fewer than 10 days)"
            if pd.isna(window["mean_pairwise_corr"])
            else f"{window['mean_pairwise_corr']:.2f}"
        )
        blocks.append(
            f"**{window['window']}** ({_day(window['start'])} to {_day(window['end'])}, {int(window['n_days'])} observations). "
            f"Average pairwise correlation {corr_text} versus {window['full_sample_mean_corr']:.2f} over the full sample.\n\n"
            + md_table(
                [
                    "Currency",
                    "Change in USD value",
                    "Regional component",
                    "Country-specific",
                    "Annualized volatility",
                    "Worst day",
                ],
                rows,
            )
        )
    note = (
        "Regional and country-specific parts add in log terms; as percentages they compound. The regional part is beta times the "
        "leave-one-out factor using full-sample betas."
    )
    return headline, "\n\n".join(blocks) + "\n\n" + note


def finding_budget(results: PipelineResults, cfg: Config, countries: dict[str, str]) -> tuple[str, str]:
    unc = results.uncertainty
    valid = results.schedule[results.schedule["budget_valid"]]
    annual = results.annual[results.annual["budget_valid"]]
    top, bottom = unc.iloc[0], unc.iloc[-1]
    second = unc.iloc[1]
    worst_row = valid.loc[valid["deviation_pct"].idxmax()]
    worst_year = annual.loc[annual["variance_pct"].idxmax()]
    headline = (
        f"**Budget uncertainty was largest in {_name(top['currency'], countries)} and smallest in {_name(bottom['currency'], countries)}.** "
        f"With budgets set at each year's first rate, the standard deviation of monthly cost deviation was "
        f"{top['std_deviation_pct']:.1f} percentage points for {top['currency']}, {second['std_deviation_pct']:.1f} for "
        f"{second['currency']} (second) and {bottom['std_deviation_pct']:.1f} for {bottom['currency']}. The worst single monthly overrun was "
        f"{pct(worst_row['deviation_pct'])} in {_name(worst_row['currency'], countries)} ({_day(worst_row['payment_date'])}); the worst full-year "
        f"overrun was {pct(worst_year['variance_pct'])} in {_name(worst_year['currency'], countries)} ({int(worst_year['year'])})."
    )
    rows = [
        [
            str(int(r["rank_by_std"])),
            _name(r["currency"], countries),
            f"{r['std_deviation_pct']:.1f}",
            f"{r['mean_abs_deviation_pct']:.1f}%",
            f"{r['p95_abs_deviation_pct']:.1f}%",
            pct(r["worst_overrun_pct"]),
            pct(r["worst_underrun_pct"]),
            pct(r["worst_annual_variance_pct"]),
        ]
        for _, r in unc.iterrows()
    ]
    detail = md_table(
        [
            "Rank",
            "Market",
            "Std of monthly deviation (pp)",
            "Mean absolute",
            "95th percentile absolute",
            "Worst overrun",
            "Worst underrun",
            "Worst annual variance",
        ],
        rows,
    )
    assumptions = (
        f"Assumptions: ${cfg.exposure.annual_usd_procurement:,.0f} per market per year, paid in {cfg.exposure.installments_per_year} equal "
        f"installments on the {cfg.exposure.payment_timing} observed business day of the payment month; budget rate = first observed rate of "
        "the calendar year; no hedging; no pass-through to revenue. A positive deviation means the installment cost more local currency than budgeted. "
        "Only percentages are compared across markets, never nominal local-currency amounts."
    )
    return headline, f"{detail}\n\n{assumptions}"


def finding_scenarios(results: PipelineResults, cfg: Config, countries: dict[str, str]) -> tuple[str, str]:
    sc = results.scenarios
    n = sc["currency"].nunique()
    parts = []
    for shock in sorted(sc["shock_pct"].unique()):
        part = sc[sc["shock_pct"] == shock]
        beyond = int((part["scenario_vs_budget_pct"] > part["history_worst_overrun_pct"]).sum())
        parts.append(f"+{shock:g}%: {beyond} of {n}")
    ref = sc["reference_date"].iloc[0]
    smallest = sc["shock_pct"].min()
    freq = (
        sc[sc["shock_pct"] == smallest]
        .sort_values("history_share_installments_ge_shock_pct", ascending=False)
        .iloc[0]
    )
    counts = {
        shock: int(
            (
                sc[sc["shock_pct"] == shock]["scenario_vs_budget_pct"]
                > sc[sc["shock_pct"] == shock]["history_worst_overrun_pct"]
            ).sum()
        )
        for shock in sorted(sc["shock_pct"].unique())
    }
    largest = max(counts)
    headline = (
        f"**Against the current-year budget, a further {largest:g}% rise in the dollar would exceed the worst historical monthly "
        f"overrun in {counts[largest]} of {n} markets; a further {smallest:g}% rise, in {counts[smallest]}.** "
        f"Scenarios are applied to rates on {_day(ref)}. Markets where the scenario cost deviation would exceed the worst historical "
        f"monthly overrun, by shock size: {'; '.join(parts)}. "
        f"Historically, installments ran at least {smallest:g}% over budget most often in {_name(freq['currency'], countries)} "
        f"({freq['history_share_installments_ge_shock_pct']:.0f}% of months)."
    )
    rows = []
    for _, r in sc.iterrows():
        rows.append(
            [
                _name(r["currency"], countries),
                f"+{r['shock_pct']:g}%",
                pct(r["reference_vs_budget_pct"]),
                pct(r["scenario_vs_budget_pct"]),
                pct(r["history_worst_overrun_pct"]),
                f"{r['history_share_installments_ge_shock_pct']:.0f}%",
            ]
        )
    detail = md_table(
        [
            "Market",
            "Hypothetical shock",
            "Current vs budget",
            "Scenario vs budget",
            "Worst historical overrun",
            "Months historically at or above shock",
        ],
        rows,
    )
    note = (
        "These are scenarios, not forecasts. Each shock multiplies the latest local-currency price of the dollar by (1 + shock). "
        "'Scenario vs budget' therefore combines the drift already accrued this year ('Current vs budget') with the shock, so it is "
        "larger than the shock alone. Historical columns describe the sample and are kept separate from the hypothetical columns."
    )
    return headline, f"{detail}\n\n{note}"


# ----------------------------------------------------------------------------- document


def _data_section(results: PipelineResults, cfg: Config, countries: dict[str, str]) -> str:
    q = results.quality
    rows = [
        [
            _name(r["currency"], countries),
            r["source_used"] + (" (fallback)" if r["fallback_used"] else ""),
            _day(r["first_date"]),
            _day(r["last_date"]),
            f"{int(r['observations_raw']):,}",
            str(int(r["dropped_by_calendar"])),
            str(int(r["longest_gap_calendar_days"])),
            str(int(r["large_moves_flagged"])),
        ]
        for _, r in q.iterrows()
    ]
    table = md_table(
        [
            "Currency",
            "Source",
            "First",
            "Last",
            "Observations",
            "Dropped by calendar",
            "Longest gap (days)",
            "Moves above threshold",
        ],
        rows,
    )
    rates = results.rates
    return (
        f"{len(rates):,} aligned weekdays from {_day(rates.index[0])} to {_day(rates.index[-1])} (calendar rule: `{cfg.cleaning.calendar}`). "
        f"All rates are local currency units per 1 USD, from the Frankfurter API.\n\n{table}\n\n"
        f"'Moves above threshold' counts one-day moves larger than {cfg.cleaning.max_abs_daily_log_move * 100:.0f}% (kept in the data, listed in "
        "`outputs/tables/flagged_large_moves.csv`). The cache manifest in `data/raw/manifest.json` records every request and when it was made."
    )


def _stress_context(cfg: Config) -> str:
    blocks = []
    for period in cfg.stress_periods:
        sources = "\n".join(f"  - [{s.title}]({s.url})" for s in period.sources)
        blocks.append(
            f"- **{period.label}** ({period.start:%d %b %Y} to {period.end:%d %b %Y}). {period.context}\n{sources}"
        )
    return (
        "Window boundaries are analyst-chosen brackets around episodes the cited sources describe; the sources do not define exact start and end days.\n\n"
        + "\n".join(blocks)
    )


INTERPRETATION = """\
These are hypotheses suggested by the results, not conclusions the data can test.

- **Shared component.** The regional factor is an average of the same currencies, so the shared part of each currency's movement is a mixture of whatever drives them together. Broad dollar strength and global risk sentiment are natural candidates, but this analysis uses no dollar index or risk variable and cannot separate them.
- **Country-specific component.** The residual combines everything that is not shared: exchange-rate regime, central-bank intervention, local policy and data surprises, and each country's trade and financing links. The data alone do not say which matters most for a given currency.
- **Low shared variance is not low risk.** A currency with a low R-squared against its neighbors can still be volatile against the dollar. Co-movement measures similarity, not size.
- **Stress windows.** A rise in average correlation inside a window means the currencies moved more alike during that episode. Windows are short, so these estimates are noisy."""


def _implications(results: PipelineResults, countries: dict[str, str]) -> str:
    unc = results.uncertainty
    top = [_name(c, countries) for c in unc["currency"].head(2)]
    reg = results.regression.set_index("currency")["r_squared"]
    if reg.max() - reg.min() >= 0.2:
        spread_text = (
            "A single regional view of dollar strength therefore describes some markets' costs much better than others, "
            "which argues for market-level budgeting."
        )
    else:
        spread_text = "The shares are similar across markets, so a regional view describes each market about equally well."
    return (
        f"- Because procurement is invoiced in dollars, each 1% rise in the local-currency price of the dollar raises local-currency cost by exactly 1% "
        f"in this model. The question for a budget is how large and how unpredictable those rises have been, market by market.\n"
        f"- Under these assumptions the most budget variance to manage sat in {top[0]} and {top[1]}. Whether to hedge, and with which tool "
        f"(forwards, options, natural hedges, local-currency pricing), depends on hedge cost, forward points and availability, which are not modelled here.\n"
        f"- The share of daily variance tied to the regional factor ranges from {reg.min() * 100:.0f}% to {reg.max() * 100:.0f}% across the six currencies. "
        f"{spread_text}\n"
        f"- A budget set at the first rate of the year absorbs the intra-year drift. Overruns in the table are the amount by which that rule was missed, "
        f"not a forecast of the next year."
    )


LIMITATIONS = """\
1. **Data sources.** With the shipped configuration, five currencies come from the ECB euro reference rates (a single daily snapshot at about 14:15 CET, with the dollar rate derived via the euro). The Vietnamese dong comes from the Monetary Authority of Singapore series, not from the State Bank of Vietnam, which is not among the sources the API offers. The two series are struck at different times of day, so day-to-day correlations involving VND are biased downward by non-synchronous timing. If the fallback blended feed is used, its mix of central-bank sources can change over time.
2. **Managed currencies.** Several of these currencies are managed to different degrees, and the dong trades within a band set by its central bank. Low measured volatility reflects policy as well as risk.
3. **Calendar.** The default calendar keeps only days on which every series has an observation, so returns that span a holiday cover more than one day. The alternative (`union_ffill`) creates zero-return days.
4. **Regional benchmark.** It averages only six currencies, includes the Singapore dollar (managed against a basket), and by default weights them equally. Because each currency is regressed on an average that contains noise from its peers, estimated betas are biased toward zero (errors-in-variables), more so when peers are few or noisy. R-squared describes association, not causation.
5. **Residual screen.** The robust scale is estimated over the full sample, so flagged days cluster in turbulent regimes, and the threshold is a judgment. Flags carry no causal claim.
6. **Stress windows.** Boundaries are chosen by the analyst; windows are short, so correlations and volatilities inside them are noisy. There are few independent episodes, so the findings are descriptive.
7. **Exposure model.** It is deliberately simple: equal installments, no hedging, no revenue-side exposure or price pass-through, no transaction costs, no forward points, one budget rule. With first-business-day payments, each January installment equals the budget rate by construction.
8. **Scenarios.** They are hypothetical, linear in the exchange rate and applied to the latest observed rate. They are not forecasts.
9. **Coverage.** Six markets are covered. Brunei (currency pegged to the Singapore dollar) and Timor-Leste (uses the US dollar) are left out by design. Cambodia, Laos and Myanmar are not included: the ECB reference rates do not cover their currencies, and consistent daily coverage from other sources was not verified."""

QUESTIONS = """\
- How much of the shared component is the dollar itself? Adding a broad dollar index and a global risk measure to the regression would separate them.
- Would a trade-weighted regional benchmark (weights from published trade data) change the betas?
- Are betas stable? Rolling or regime-dependent betas would show whether co-movement rose in stress.
- What would hedging have cost? Forward points (interest differentials) and option premia would turn the budget-uncertainty ranking into a cost-benefit comparison.
- Does payment timing matter? Re-running with last-business-day payments or quarterly installments is a one-line change in `config.yaml`.
- Can the same screen be run on other emerging-market blocs using the same code?"""


def build_findings(results: PipelineResults, cfg: Config, generated_on: date) -> Findings:
    """Assemble the findings note and the headline bullets for the README."""
    countries = {spec.code: spec.country for spec in cfg.data.currencies}
    f1 = finding_dollar(results, countries)
    f2 = finding_regional(results, cfg, countries)
    f3 = finding_stress(results, countries)
    f4 = finding_budget(results, cfg, countries)
    f5 = finding_scenarios(results, cfg, countries)
    findings = [f1, f2, f3, f4, f5]
    titles = [
        "Dollar strength",
        "Regional versus country-specific",
        "Stress windows",
        "Budget uncertainty",
        "Scenarios against history",
    ]
    body = "\n\n".join(
        f"### Finding {i}: {title}\n\n{headline}\n\n{detail}"
        for i, (title, (headline, detail)) in enumerate(zip(titles, findings, strict=True), 1)
    )
    markdown = f"""# Findings: the cost of a strong dollar across Southeast Asia

*Generated by `python main.py` on {generated_on:%d %B %Y}. Every number below is computed in that run from the data in `data/raw`; nothing is typed in by hand, and the next run overwrites this file. Conventions: rates are local currency per USD; a currency's value is USD per local unit; returns are log changes in that value, so a negative return means the local currency weakened.*

## 1. Data used and quality

{_data_section(results, cfg, countries)}

## 2. Findings

{body}

## 3. Economic interpretation

{INTERPRETATION}

## 4. Commercial implications

{_implications(results, countries)}

## 5. Limitations

{LIMITATIONS}

## 6. Further questions

{QUESTIONS}

## 7. Stress-window context and sources

{_stress_context(cfg)}
"""
    return Findings(markdown=markdown, headlines=[h for h, _ in findings])


def write_findings(path: Path, markdown: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def update_readme(readme_path: Path, headlines: list[str], generated_on: date, data_end: date) -> bool:
    """Replace the block between the findings markers in the README. Returns True if updated."""
    if not readme_path.is_file():
        log.warning("README not found at %s; findings block not updated", readme_path)
        return False
    text = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.DOTALL)
    if not pattern.search(text):
        log.warning("README has no findings markers; findings block not updated")
        return False
    bullets = "\n".join(f"- {h}" for h in headlines)
    block = (
        f"{README_START}\n"
        f"*Generated by `python main.py` on {generated_on:%d %B %Y} from data through {data_end:%d %B %Y}. "
        "Full note with tables, caveats and sources: [research/findings.md](research/findings.md).*\n\n"
        f"{bullets}\n"
        f"{README_END}"
    )
    readme_path.write_text(pattern.sub(lambda _: block, text), encoding="utf-8")
    return True
