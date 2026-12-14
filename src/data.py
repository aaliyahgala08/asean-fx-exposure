"""Download daily FX rates from the Frankfurter API, with retries and a local cache.

Everything is requested as USD-based quotes, so each rate reads "local currency units per
1 USD". Requests are split into calendar-year chunks; each chunk is cached as a CSV file and
recorded in a manifest (URL, parameters, retrieval time) so results can be audited and
reproduced without the network.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import CurrencySpec, DataConfig

log = logging.getLogger(__name__)

BLEND = "BLEND"
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MANIFEST_NAME = "manifest.json"


class DataFetchError(RuntimeError):
    """Raised when rates cannot be downloaded and no cached copy is available."""


@dataclass
class RawData:
    """Downloaded rates in long format plus where each series came from."""

    rates: pd.DataFrame  # columns: date, currency, rate (local per USD, as quoted by the source)
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)


# ----------------------------------------------------------------------------- HTTP


def fetch_json(
    session: Any,
    url: str,
    params: dict[str, str],
    *,
    timeout: float,
    max_retries: int,
    backoff_seconds: float,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """GET a JSON document, retrying network errors and 429/5xx with exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
        else:
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError as exc:
                    raise DataFetchError(f"Response from {url} was not valid JSON") from exc
            if response.status_code not in RETRY_STATUS:
                raise DataFetchError(f"HTTP {response.status_code} from {url} with {params}")
            last_error = DataFetchError(f"HTTP {response.status_code}")
        if attempt < max_retries:
            delay = backoff_seconds * 2**attempt
            log.warning("Request failed (%s); retrying in %.1fs", last_error, delay)
            sleep(delay)
    raise DataFetchError(f"Giving up on {url} after {max_retries + 1} attempts: {last_error}")


def parse_payload(payload: Any) -> pd.DataFrame:
    """Turn the API's list of {date, base, quote, rate} objects into a long DataFrame."""
    if not isinstance(payload, list):
        raise DataFetchError(f"Unexpected response shape: {str(payload)[:200]}")
    rows = [
        (item["date"], item["quote"], item["rate"])
        for item in payload
        if isinstance(item, dict) and {"date", "quote", "rate"} <= item.keys()
    ]
    if len(rows) < len(payload):
        log.warning("Skipped %d malformed records in API response", len(payload) - len(rows))
    frame = pd.DataFrame(rows, columns=["date", "currency", "rate"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", format="ISO8601")
    frame["rate"] = pd.to_numeric(frame["rate"], errors="coerce")
    return frame.dropna(subset=["date", "rate"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- cache


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split [start, end] into calendar-year pieces."""
    chunks: list[tuple[date, date]] = []
    current = start
    while current <= end:
        chunk_end = min(date(current.year, 12, 31), end)
        chunks.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)
    return chunks


def chunk_path(cache_dir: Path, provider: str, codes: list[str], start: date, end: date) -> Path:
    """Cache file for one provider, currency set and date chunk."""
    return cache_dir / provider.lower() / f"{'-'.join(sorted(codes))}_{start}_{end}.csv"


def read_manifest(cache_dir: Path) -> dict[str, dict[str, Any]]:
    path = cache_dir / MANIFEST_NAME
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        log.warning("Ignoring unreadable cache manifest %s", path)
        return {}


def write_manifest(cache_dir: Path, manifest: dict[str, dict[str, Any]]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True)
    (cache_dir / MANIFEST_NAME).write_text(text + "\n", encoding="utf-8")


def is_fresh(entry: dict[str, Any] | None, chunk_end: date, now: datetime, ttl_hours: float) -> bool:
    """A cached chunk is usable if it was fetched after the chunk ended, or recently enough."""
    if not entry or "retrieved_at" not in entry:
        return False
    retrieved = datetime.fromisoformat(entry["retrieved_at"])
    if retrieved.date() > chunk_end + timedelta(days=2):
        return True  # the chunk was already complete when it was downloaded
    return now - retrieved < timedelta(hours=ttl_hours)


def _read_chunk_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame[["date", "currency", "rate"]]


# ----------------------------------------------------------------------------- download


def _fetch_group(
    cfg: DataConfig,
    provider: str,
    codes: list[str],
    session: Any,
    *,
    refresh: bool,
    offline: bool,
    now: datetime,
    sleep: Callable[[float], None],
) -> tuple[pd.DataFrame, str | None]:
    """Fetch (or load from cache) every year chunk for one provider and currency set."""
    end = cfg.end_date or date(now.year, 12, 31)
    manifest = read_manifest(cfg.cache_dir)
    frames: list[pd.DataFrame] = []
    retrieved: list[str] = []

    for start_, end_ in year_chunks(cfg.start_date, end):
        path = chunk_path(cfg.cache_dir, provider, codes, start_, end_)
        key = path.relative_to(cfg.cache_dir).as_posix()
        entry = manifest.get(key)
        cached = path.is_file()
        if cached and not refresh and (offline or is_fresh(entry, end_, now, cfg.cache_ttl_hours)):
            frames.append(_read_chunk_csv(path))
            if entry:
                retrieved.append(entry["retrieved_at"])
            continue
        if offline:
            raise DataFetchError(f"Offline mode and no cached data at {path}")

        params = {
            "from": start_.isoformat(),
            "to": end_.isoformat(),
            "base": "USD",
            "quotes": ",".join(codes),
        }
        if provider != BLEND:
            params["providers"] = provider
        url = f"{cfg.base_url}/rates"
        try:
            payload = fetch_json(
                session,
                url,
                params,
                timeout=cfg.request_timeout_seconds,
                max_retries=cfg.max_retries,
                backoff_seconds=cfg.backoff_seconds,
                sleep=sleep,
            )
            frame = parse_payload(payload)
            frame = frame[frame["currency"].isin(codes)]
        except DataFetchError as exc:
            if not cached:
                raise
            log.warning("Download failed (%s); using stale cache %s", exc, path)
            frames.append(_read_chunk_csv(path))
            if entry:
                retrieved.append(entry["retrieved_at"])
            continue

        if frame.empty:
            log.warning("%s returned no rows for %s between %s and %s", provider, codes, start_, end_)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, date_format="%Y-%m-%d")
        stamp = now.isoformat()
        manifest[key] = {"url": url, "params": params, "retrieved_at": stamp, "rows": int(len(frame))}
        write_manifest(cfg.cache_dir, manifest)
        retrieved.append(stamp)
        frames.append(frame)

    combined = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "currency", "rate"])
    )
    return combined, (max(retrieved) if retrieved else None)


def download_rates(
    cfg: DataConfig,
    session: Any | None = None,
    *,
    refresh: bool = False,
    offline: bool = False,
    now: datetime | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RawData:
    """Download every configured currency, using fallbacks and the cache where needed."""
    now = now or datetime.now(UTC)
    session = session or requests.Session()

    by_provider: dict[str, list[CurrencySpec]] = {}
    for spec in cfg.currencies:
        by_provider.setdefault(spec.provider, []).append(spec)

    frames: list[pd.DataFrame] = []
    provenance: dict[str, dict[str, Any]] = {}
    for provider, specs in by_provider.items():
        codes = [spec.code for spec in specs]
        group_error: DataFetchError | None = None
        group = pd.DataFrame(columns=["date", "currency", "rate"])
        stamp: str | None = None
        try:
            group, stamp = _fetch_group(
                cfg, provider, codes, session, refresh=refresh, offline=offline, now=now, sleep=sleep
            )
        except DataFetchError as exc:
            group_error = exc
            log.error("Provider %s failed for %s: %s", provider, codes, exc)

        for spec in specs:
            part = group[group["currency"] == spec.code]
            used, used_stamp = provider, stamp
            if part.empty:
                if spec.fallback_provider is None:
                    reason = group_error or "the provider returned no rows"
                    raise DataFetchError(f"No data for {spec.code} from {provider}: {reason}")
                log.warning(
                    "No %s data from %s; falling back to %s", spec.code, provider, spec.fallback_provider
                )
                part, used_stamp = _fetch_group(
                    cfg,
                    spec.fallback_provider,
                    [spec.code],
                    session,
                    refresh=refresh,
                    offline=offline,
                    now=now,
                    sleep=sleep,
                )
                part = part[part["currency"] == spec.code]
                if part.empty:
                    raise DataFetchError(
                        f"No data for {spec.code} from {provider} or {spec.fallback_provider}"
                    )
                used = spec.fallback_provider
            frames.append(part)
            provenance[spec.code] = {
                "requested_provider": provider,
                "provider": used,
                "fallback_used": used != provider,
                "retrieved_at": used_stamp,
            }

    return RawData(rates=pd.concat(frames, ignore_index=True), provenance=provenance)
