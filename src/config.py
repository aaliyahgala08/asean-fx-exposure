"""Load and validate the YAML configuration into typed, immutable objects."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

QUOTE_CONVENTIONS = ("local_per_usd", "usd_per_local")
CALENDARS = ("intersection", "union_ffill")
PAYMENT_TIMINGS = ("first", "last")
VALID_INSTALLMENTS = (1, 2, 3, 4, 6, 12)


class ConfigError(ValueError):
    """Raised when the configuration file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class CurrencySpec:
    """One currency to download and where to get it from."""

    code: str
    country: str
    provider: str
    fallback_provider: str | None = None
    quote_convention: str = "local_per_usd"


@dataclass(frozen=True)
class DataConfig:
    base_url: str
    start_date: date
    end_date: date | None
    cache_dir: Path
    cache_ttl_hours: float
    request_timeout_seconds: float
    max_retries: int
    backoff_seconds: float
    currencies: tuple[CurrencySpec, ...]


@dataclass(frozen=True)
class CleaningConfig:
    calendar: str
    max_ffill_days: int
    max_abs_daily_log_move: float
    min_observations: int


@dataclass(frozen=True)
class AnalysisConfig:
    trading_days_per_year: int
    volatility_window: int
    benchmark_weights: dict[str, float] | None
    residual_z_threshold: float
    episode_gap_days: int
    robustness_horizon_days: int = 5


@dataclass(frozen=True)
class ExposureConfig:
    annual_usd_procurement: float
    installments_per_year: int
    payment_timing: str
    shocks: tuple[float, ...]


@dataclass(frozen=True)
class Source:
    title: str
    url: str


@dataclass(frozen=True)
class StressPeriod:
    key: str
    label: str
    start: date
    end: date
    context: str
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class OutputConfig:
    figures_dir: Path
    tables_dir: Path
    findings_path: Path
    readme_path: Path
    figure_dpi: int


@dataclass(frozen=True)
class Config:
    data: DataConfig
    cleaning: CleaningConfig
    analysis: AnalysisConfig
    exposure: ExposureConfig
    stress_periods: tuple[StressPeriod, ...]
    output: OutputConfig
    root: Path

    @property
    def codes(self) -> list[str]:
        """Currency codes in configured order."""
        return [spec.code for spec in self.data.currencies]


def _as_date(value: Any, field: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ConfigError(f"{field}: '{value}' is not a YYYY-MM-DD date") from exc


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"Missing or invalid section '{name}'")
    return section


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ConfigError(f"Missing '{key}' in section '{where}'")
    return section[key]


def _positive(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{field}: '{value}' is not a number") from exc
    if number <= 0:
        raise ConfigError(f"{field} must be positive, got {number}")
    return number


def _parse_currencies(raw: Any) -> tuple[CurrencySpec, ...]:
    if not isinstance(raw, dict) or not raw:
        raise ConfigError("data.currencies must be a non-empty mapping")
    specs = []
    for code, body in raw.items():
        if not isinstance(body, dict) or "provider" not in body:
            raise ConfigError(f"data.currencies.{code} needs at least a 'provider'")
        convention = str(body.get("quote_convention", "local_per_usd"))
        if convention not in QUOTE_CONVENTIONS:
            raise ConfigError(f"data.currencies.{code}.quote_convention must be one of {QUOTE_CONVENTIONS}")
        fallback = body.get("fallback_provider")
        specs.append(
            CurrencySpec(
                code=str(code).upper(),
                country=str(body.get("country", code)),
                provider=str(body["provider"]).upper(),
                fallback_provider=None if fallback is None else str(fallback).upper(),
                quote_convention=convention,
            )
        )
    if len(specs) < 3:
        raise ConfigError("At least 3 currencies are needed for a leave-one-out regional benchmark")
    return tuple(specs)


def _parse_stress_periods(raw: Any) -> tuple[StressPeriod, ...]:
    periods = []
    for item in raw or []:
        start = _as_date(item.get("start"), "stress_periods.start")
        end = _as_date(item.get("end"), "stress_periods.end")
        if end <= start:
            raise ConfigError(f"Stress period '{item.get('key')}' must end after it starts")
        sources = tuple(Source(title=s["title"], url=s["url"]) for s in item.get("sources", []))
        periods.append(
            StressPeriod(
                key=str(item["key"]),
                label=str(item["label"]),
                start=start,
                end=end,
                context=" ".join(str(item.get("context", "")).split()),
                sources=sources,
            )
        )
    return tuple(periods)


def parse_config(raw: dict[str, Any], root: Path) -> Config:
    """Validate a raw mapping (the parsed YAML) and build a Config."""
    data_raw = _section(raw, "data")
    start = _as_date(_require(data_raw, "start_date", "data"), "data.start_date")
    end_raw = data_raw.get("end_date")
    end = None if end_raw is None else _as_date(end_raw, "data.end_date")
    if end is not None and end <= start:
        raise ConfigError("data.end_date must be after data.start_date")
    data = DataConfig(
        base_url=str(_require(data_raw, "base_url", "data")).rstrip("/"),
        start_date=start,
        end_date=end,
        cache_dir=root / str(data_raw.get("cache_dir", "data/raw")),
        cache_ttl_hours=float(data_raw.get("cache_ttl_hours", 24)),
        request_timeout_seconds=_positive(
            data_raw.get("request_timeout_seconds", 30), "request_timeout_seconds"
        ),
        max_retries=int(data_raw.get("max_retries", 4)),
        backoff_seconds=float(data_raw.get("backoff_seconds", 1.5)),
        currencies=_parse_currencies(data_raw.get("currencies")),
    )

    clean_raw = _section(raw, "cleaning")
    calendar = str(clean_raw.get("calendar", "intersection"))
    if calendar not in CALENDARS:
        raise ConfigError(f"cleaning.calendar must be one of {CALENDARS}")
    cleaning = CleaningConfig(
        calendar=calendar,
        max_ffill_days=int(clean_raw.get("max_ffill_days", 3)),
        max_abs_daily_log_move=_positive(
            clean_raw.get("max_abs_daily_log_move", 0.05), "max_abs_daily_log_move"
        ),
        min_observations=int(clean_raw.get("min_observations", 250)),
    )

    an_raw = _section(raw, "analysis")
    weights = an_raw.get("benchmark_weights")
    codes = {spec.code for spec in data.currencies}
    if weights is not None:
        weights = {str(k).upper(): _positive(v, f"benchmark_weights.{k}") for k, v in weights.items()}
        unknown = set(weights) - codes
        missing = codes - set(weights)
        if unknown or missing:
            raise ConfigError(
                f"benchmark_weights must list exactly the configured currencies "
                f"(unknown: {sorted(unknown)}, missing: {sorted(missing)})"
            )
    analysis = AnalysisConfig(
        trading_days_per_year=int(an_raw.get("trading_days_per_year", 252)),
        volatility_window=int(_positive(an_raw.get("volatility_window", 30), "volatility_window")),
        benchmark_weights=weights,
        residual_z_threshold=_positive(an_raw.get("residual_z_threshold", 4.0), "residual_z_threshold"),
        episode_gap_days=int(an_raw.get("episode_gap_days", 7)),
        robustness_horizon_days=int(
            _positive(an_raw.get("robustness_horizon_days", 5), "robustness_horizon_days")
        ),
    )
    if analysis.robustness_horizon_days < 2:
        raise ConfigError("analysis.robustness_horizon_days must be at least 2")

    ex_raw = _section(raw, "exposure")
    installments = int(ex_raw.get("installments_per_year", 12))
    if installments not in VALID_INSTALLMENTS:
        raise ConfigError(f"exposure.installments_per_year must be one of {VALID_INSTALLMENTS}")
    timing = str(ex_raw.get("payment_timing", "first"))
    if timing not in PAYMENT_TIMINGS:
        raise ConfigError(f"exposure.payment_timing must be one of {PAYMENT_TIMINGS}")
    shocks = tuple(_positive(s, "exposure.shocks") for s in ex_raw.get("shocks", [0.05, 0.10, 0.15]))
    if not shocks:
        raise ConfigError("exposure.shocks must contain at least one shock")
    exposure = ExposureConfig(
        annual_usd_procurement=_positive(
            ex_raw.get("annual_usd_procurement", 10_000_000), "annual_usd_procurement"
        ),
        installments_per_year=installments,
        payment_timing=timing,
        shocks=shocks,
    )

    out_raw = _section(raw, "output")
    output = OutputConfig(
        figures_dir=root / str(out_raw.get("figures_dir", "outputs/figures")),
        tables_dir=root / str(out_raw.get("tables_dir", "outputs/tables")),
        findings_path=root / str(out_raw.get("findings_path", "research/findings.md")),
        readme_path=root / str(out_raw.get("readme_path", "README.md")),
        figure_dpi=int(out_raw.get("figure_dpi", 200)),
    )

    return Config(
        data=data,
        cleaning=cleaning,
        analysis=analysis,
        exposure=exposure,
        stress_periods=_parse_stress_periods(raw.get("stress_periods")),
        output=output,
        root=root,
    )


def load_config(path: str | Path = "config.yaml") -> Config:
    """Read a YAML file and return a validated Config."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    return parse_config(raw, root=path.parent)
