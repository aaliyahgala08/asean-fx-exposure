from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest
import requests

from src.config import Config, CurrencySpec
from src.data import (
    DataFetchError,
    download_rates,
    fetch_json,
    is_fresh,
    parse_payload,
    read_manifest,
    year_chunks,
)
from tests.synthetic import FIXED_NOW, FakeResponse, FakeSession


def no_sleep(_: float) -> None:
    return None


# ------------------------------------------------------------------ pure helpers


def test_year_chunks_split_on_calendar_years() -> None:
    assert year_chunks(date(2018, 1, 1), date(2019, 3, 15)) == [
        (date(2018, 1, 1), date(2018, 12, 31)),
        (date(2019, 1, 1), date(2019, 3, 15)),
    ]
    assert year_chunks(date(2020, 5, 2), date(2020, 5, 9)) == [(date(2020, 5, 2), date(2020, 5, 9))]


def test_parse_payload_reads_the_api_format_and_skips_malformed_records() -> None:
    payload = [
        {"date": "2018-01-02", "base": "USD", "quote": "IDR", "rate": 13547},
        {"date": "2018-01-02", "base": "USD", "quote": "MYR", "rate": "4.032"},
        {"date": "2018-01-03", "base": "USD", "quote": "IDR"},  # no rate
        {"date": "not-a-date", "base": "USD", "quote": "IDR", "rate": 1},
        "garbage",
    ]
    frame = parse_payload(payload)
    assert list(frame.columns) == ["date", "currency", "rate"]
    assert len(frame) == 2
    assert frame["rate"].tolist() == [13547.0, 4.032]
    assert frame["date"].iloc[0] == pd.Timestamp("2018-01-02")


def test_parse_payload_rejects_non_list_and_accepts_empty() -> None:
    with pytest.raises(DataFetchError):
        parse_payload({"message": "not found"})
    assert parse_payload([]).empty


def test_is_fresh_rules() -> None:
    chunk_end = date(2025, 12, 31)
    long_after = {"retrieved_at": datetime(2026, 3, 1, tzinfo=UTC).isoformat()}
    assert is_fresh(long_after, chunk_end, FIXED_NOW, 24)  # downloaded after the year ended: final
    recent = {"retrieved_at": (FIXED_NOW - timedelta(hours=3)).isoformat()}
    assert is_fresh(recent, date(2026, 12, 31), FIXED_NOW, 24)
    old = {"retrieved_at": (FIXED_NOW - timedelta(hours=30)).isoformat()}
    assert not is_fresh(old, date(2026, 12, 31), FIXED_NOW, 24)  # year still open and entry is old
    assert not is_fresh(None, chunk_end, FIXED_NOW, 24)
    assert not is_fresh({}, chunk_end, FIXED_NOW, 24)


# ------------------------------------------------------------------ HTTP behaviour


class ScriptedSession:
    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def get(self, url: str, params: dict | None = None, timeout: float = 0) -> FakeResponse:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_fetch_json_retries_with_exponential_backoff_then_succeeds() -> None:
    session = ScriptedSession(
        [requests.Timeout("slow"), FakeResponse(503, None), FakeResponse(200, [{"ok": 1}])]
    )
    delays: list[float] = []
    result = fetch_json(session, "u", {}, timeout=1, max_retries=4, backoff_seconds=2.0, sleep=delays.append)
    assert result == [{"ok": 1}]
    assert session.calls == 3
    assert delays == [2.0, 4.0]


def test_fetch_json_does_not_retry_client_errors() -> None:
    session = ScriptedSession([FakeResponse(404, None)])
    with pytest.raises(DataFetchError, match="HTTP 404"):
        fetch_json(session, "u", {}, timeout=1, max_retries=4, backoff_seconds=1, sleep=no_sleep)
    assert session.calls == 1


def test_fetch_json_gives_up_after_max_retries() -> None:
    session = ScriptedSession([FakeResponse(500, None)] * 3)
    with pytest.raises(DataFetchError, match="after 3 attempts"):
        fetch_json(session, "u", {}, timeout=1, max_retries=2, backoff_seconds=0, sleep=no_sleep)
    assert session.calls == 3


# ------------------------------------------------------------------ download_rates


def test_download_groups_currencies_by_provider(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    session = FakeSession(synthetic_rates)
    raw = download_rates(cfg.data, session, now=FIXED_NOW, sleep=no_sleep)

    providers = {call.get("providers") for call in session.calls}
    assert providers == {"ECB", "MAS"}
    ecb_calls = [c for c in session.calls if c.get("providers") == "ECB"]
    assert all(c["quotes"] == "IDR,MYR,PHP,SGD,THB" and c["base"] == "USD" for c in ecb_calls)
    assert len(ecb_calls) == 9  # one request per calendar year 2018-2026
    assert set(raw.rates["currency"]) == set(cfg.codes)
    assert raw.provenance["VND"]["provider"] == "MAS"
    assert raw.provenance["IDR"]["fallback_used"] is False


def test_second_run_uses_the_cache(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    session = FakeSession(synthetic_rates)
    first = download_rates(cfg.data, session, now=FIXED_NOW, sleep=no_sleep)
    calls_after_first = len(session.calls)
    second = download_rates(cfg.data, session, now=FIXED_NOW + timedelta(hours=1), sleep=no_sleep)
    assert len(session.calls) == calls_after_first
    pd.testing.assert_frame_equal(
        first.rates.sort_values(["currency", "date"]).reset_index(drop=True),
        second.rates.sort_values(["currency", "date"]).reset_index(drop=True),
    )
    manifest = read_manifest(cfg.data.cache_dir)
    assert len(manifest) == 18  # 9 years x 2 providers
    first_key = sorted(manifest)[0]
    assert set(manifest[first_key]) == {"url", "params", "retrieved_at", "rows"}


def test_only_the_open_year_is_refetched_after_the_ttl(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    session = FakeSession(synthetic_rates)
    download_rates(cfg.data, session, now=FIXED_NOW, sleep=no_sleep)
    before = len(session.calls)
    download_rates(cfg.data, session, now=FIXED_NOW + timedelta(days=2), sleep=no_sleep)
    refetched = session.calls[before:]
    assert len(refetched) == 2  # 2026 for ECB and for MAS
    assert all(call["from"] == "2026-01-01" for call in refetched)


def test_refresh_forces_a_new_download(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    session = FakeSession(synthetic_rates)
    download_rates(cfg.data, session, now=FIXED_NOW, sleep=no_sleep)
    before = len(session.calls)
    download_rates(cfg.data, session, refresh=True, now=FIXED_NOW, sleep=no_sleep)
    assert len(session.calls) == before + 18


def test_stale_cache_is_used_when_the_api_fails(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    download_rates(cfg.data, FakeSession(synthetic_rates), now=FIXED_NOW, sleep=no_sleep)
    broken = FakeSession(synthetic_rates, always_fail=True)
    raw = download_rates(cfg.data, broken, refresh=True, now=FIXED_NOW, sleep=no_sleep)
    assert len(broken.calls) > 0
    assert set(raw.rates["currency"]) == set(cfg.codes)


def test_failure_without_cache_raises_a_clear_error(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    session = FakeSession(synthetic_rates, always_fail=True)
    with pytest.raises(DataFetchError):
        download_rates(cfg.data, session, now=FIXED_NOW, sleep=no_sleep)


def test_transient_failures_are_retried(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    session = FakeSession(synthetic_rates, fail_first=2)
    raw = download_rates(cfg.data, session, now=FIXED_NOW, sleep=no_sleep)
    assert len(raw.rates) > 0
    assert len(session.calls) == 18 + 2


def test_offline_mode_uses_cache_only(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    with pytest.raises(DataFetchError, match="Offline"):
        download_rates(cfg.data, FakeSession(synthetic_rates), offline=True, now=FIXED_NOW)
    download_rates(cfg.data, FakeSession(synthetic_rates), now=FIXED_NOW, sleep=no_sleep)
    session = FakeSession(synthetic_rates)
    raw = download_rates(cfg.data, session, offline=True, now=FIXED_NOW + timedelta(days=2))
    assert session.calls == []
    assert len(raw.rates) > 0


def test_fallback_provider_is_used_when_primary_returns_nothing(
    cfg: Config, synthetic_rates: pd.DataFrame
) -> None:
    session = FakeSession(synthetic_rates, empty_providers=("MAS",))
    raw = download_rates(cfg.data, session, now=FIXED_NOW, sleep=no_sleep)
    assert raw.provenance["VND"] == {
        "requested_provider": "MAS",
        "provider": "BLEND",
        "fallback_used": True,
        "retrieved_at": raw.provenance["VND"]["retrieved_at"],
    }
    blend_calls = [c for c in session.calls if "providers" not in c]
    assert blend_calls and all(c["quotes"] == "VND" for c in blend_calls)
    assert "VND" in set(raw.rates["currency"])


def test_missing_data_without_a_fallback_is_an_error(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    no_fallback = tuple(
        replace(spec, fallback_provider=None) if spec.code == "VND" else spec for spec in cfg.data.currencies
    )
    data_cfg = replace(cfg.data, currencies=no_fallback)
    session = FakeSession(synthetic_rates, empty_providers=("MAS",))
    with pytest.raises(DataFetchError, match="VND"):
        download_rates(data_cfg, session, now=FIXED_NOW, sleep=no_sleep)


def test_cache_files_are_plain_csv(cfg: Config, synthetic_rates: pd.DataFrame) -> None:
    download_rates(cfg.data, FakeSession(synthetic_rates), now=FIXED_NOW, sleep=no_sleep)
    files = sorted(cfg.data.cache_dir.glob("mas/*.csv"))
    assert len(files) == 9
    frame = pd.read_csv(files[0])
    assert list(frame.columns) == ["date", "currency", "rate"]
    manifest = json.loads((cfg.data.cache_dir / "manifest.json").read_text())
    assert any(key.startswith("mas/VND_2018-01-01_2018-12-31") for key in manifest)


def test_currency_spec_is_hashable_and_frozen() -> None:
    spec = CurrencySpec(code="IDR", country="Indonesia", provider="ECB")
    with pytest.raises(AttributeError):
        spec.code = "MYR"  # type: ignore[misc]
