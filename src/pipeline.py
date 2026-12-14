"""Run the whole analysis: download, clean, analyse, model exposure, draw charts, write findings."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src import analysis, cleaning, exposure
from src.config import Config
from src.data import download_rates

log = logging.getLogger(__name__)


@dataclass
class PipelineResults:
    """Everything computed by one run; the report and charts read from here."""

    rates: pd.DataFrame
    returns: pd.DataFrame
    quality: pd.DataFrame
    flagged_moves: pd.DataFrame
    indexed: pd.DataFrame
    volatility: pd.DataFrame
    correlation: pd.DataFrame
    mean_correlation: float
    horizon_correlation: pd.DataFrame
    performance: pd.DataFrame
    drawdowns: pd.DataFrame
    regional_factor: pd.Series
    regional_index: pd.Series
    loo_factors: pd.DataFrame
    regression: pd.DataFrame
    residuals: pd.DataFrame
    episodes: pd.DataFrame
    stress_by_currency: pd.DataFrame
    stress_summary: pd.DataFrame
    schedule: pd.DataFrame
    annual: pd.DataFrame
    uncertainty: pd.DataFrame
    scenarios: pd.DataFrame
    figures: list[Path] = field(default_factory=list)
    findings_path: Path | None = None


def analyse(
    rates: pd.DataFrame, quality: pd.DataFrame, flagged: pd.DataFrame, cfg: Config
) -> PipelineResults:
    """Every calculation, with no file or network access (easy to test)."""
    an_cfg = cfg.analysis
    countries = {spec.code: spec.country for spec in cfg.data.currencies}
    returns = analysis.log_returns(rates)
    corr = analysis.correlation_matrix(returns)
    mean_corr = analysis.mean_pairwise_correlation(corr)
    factor = analysis.regional_factor(returns, an_cfg.benchmark_weights)
    loo = analysis.leave_one_out_factors(returns, an_cfg.benchmark_weights)
    regression, residuals = analysis.regional_regressions(returns, loo, an_cfg.trading_days_per_year)
    stress_by_ccy, stress_summary = analysis.stress_window_tables(
        returns, loo, regression, cfg.stress_periods, an_cfg.trading_days_per_year, mean_corr
    )
    schedule = exposure.procurement_schedule(rates, countries, cfg.exposure)
    annual = exposure.annual_summary(schedule, cfg.exposure)
    return PipelineResults(
        rates=rates,
        returns=returns,
        quality=quality,
        flagged_moves=flagged,
        indexed=analysis.indexed_performance(rates),
        volatility=analysis.rolling_volatility(
            returns, an_cfg.volatility_window, an_cfg.trading_days_per_year
        ),
        correlation=corr,
        mean_correlation=mean_corr,
        horizon_correlation=analysis.horizon_correlation(rates, an_cfg.robustness_horizon_days),
        performance=analysis.performance_summary(rates, returns, an_cfg.trading_days_per_year),
        drawdowns=analysis.max_drawdown_table(rates),
        regional_factor=factor,
        regional_index=analysis.regional_index(factor),
        loo_factors=loo,
        regression=regression,
        residuals=residuals,
        episodes=analysis.residual_episodes(residuals, an_cfg.residual_z_threshold, an_cfg.episode_gap_days),
        stress_by_currency=stress_by_ccy,
        stress_summary=stress_summary,
        schedule=schedule,
        annual=annual,
        uncertainty=exposure.budget_uncertainty(schedule, annual),
        scenarios=exposure.shock_scenarios(rates, schedule, cfg.exposure),
    )


def save_tables(results: PipelineResults, cfg: Config) -> list[Path]:
    """Write each result table to outputs/tables as CSV."""
    out = cfg.output.tables_dir
    out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {
        "data_quality": results.quality,
        "flagged_large_moves": results.flagged_moves,
        "rates_clean": results.rates,
        "performance_summary": results.performance,
        "max_drawdown": results.drawdowns,
        "correlation_matrix": results.correlation,
        "correlation_matrix_horizon": results.horizon_correlation,
        "regional_benchmark": pd.concat([results.regional_factor, results.regional_index], axis=1),
        "regional_regression": results.regression,
        "residual_episodes": results.episodes,
        "stress_by_currency": results.stress_by_currency,
        "stress_summary": results.stress_summary,
        "procurement_schedule": results.schedule,
        "procurement_annual": results.annual,
        "budget_uncertainty": results.uncertainty,
        "scenarios": results.scenarios,
    }
    paths = []
    for name, table in tables.items():
        path = out / f"{name}.csv"
        keep_index = name in {
            "rates_clean",
            "correlation_matrix",
            "correlation_matrix_horizon",
            "regional_benchmark",
        }
        table.to_csv(path, index=keep_index, float_format="%.6g")
        paths.append(path)
    return paths


def run_pipeline(
    cfg: Config,
    *,
    refresh: bool = False,
    offline: bool = False,
    make_figures: bool = True,
    session: Any | None = None,
    now: datetime | None = None,
) -> PipelineResults:
    """Download, clean, analyse and write every output. Returns the computed results."""
    from src import report, visualization  # imported here so analysis can be used without matplotlib

    now = now or datetime.now(UTC)
    log.info("Downloading rates for %s", ", ".join(cfg.codes))
    raw = download_rates(cfg.data, session, refresh=refresh, offline=offline, now=now)

    log.info("Cleaning")
    clean = cleaning.clean_rates(
        raw.rates,
        cfg.data.currencies,
        cfg.cleaning,
        start=pd.Timestamp(cfg.data.start_date),
        end=None if cfg.data.end_date is None else pd.Timestamp(cfg.data.end_date),
        provenance=raw.provenance,
    )
    log.info(
        "%d aligned observations, %s to %s",
        len(clean.rates),
        clean.rates.index[0].date(),
        clean.rates.index[-1].date(),
    )

    log.info("Analysing")
    results = analyse(clean.rates, clean.quality, clean.flagged_moves, cfg)
    save_tables(results, cfg)

    if make_figures:
        log.info("Drawing charts")
        results.figures = visualization.make_all_figures(results, cfg)

    log.info("Writing findings")
    findings = report.build_findings(results, cfg, generated_on=now.date())
    results.findings_path = report.write_findings(cfg.output.findings_path, findings.markdown)
    report.update_readme(
        cfg.output.readme_path,
        findings.headlines,
        generated_on=now.date(),
        data_end=clean.rates.index[-1].date(),
    )
    return results
