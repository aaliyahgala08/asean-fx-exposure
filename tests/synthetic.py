"""SYNTHETIC test data. Nothing in this file is real market data.

It builds random-walk exchange rates with a known common factor, plus a fake Frankfurter
session that serves them in the API's response format, so the whole pipeline can be tested
offline. The numbers are only meant to exercise the code.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
import requests

LEVELS = {"IDR": 14000.0, "MYR": 4.1, "PHP": 50.0, "SGD": 1.34, "THB": 32.0, "VND": 23000.0}
BETAS = {"IDR": 1.3, "MYR": 0.9, "PHP": 1.0, "SGD": 0.5, "THB": 1.1, "VND": 0.1}


def make_synthetic_rates(
    start: str = "2018-01-01",
    end: str = "2026-12-31",
    seed: int = 7,
    jump: tuple[str, str, float] | None = ("THB", "2021-06-15", -0.06),
) -> pd.DataFrame:
    """Weekday local-per-USD rates driven by one common factor plus country noise.

    `jump` adds a one-day country-specific fall of the given log size to one currency.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    factor = rng.normal(0.0, 0.004, n)
    columns = {}
    for code, level in LEVELS.items():
        noise = rng.normal(0.0, 0.002 if code != "VND" else 0.0004, n)
        returns = BETAS[code] * factor + noise
        if jump and jump[0] == code:
            returns[dates.get_loc(pd.Timestamp(jump[1]))] += jump[2]
        columns[code] = level / np.exp(np.cumsum(returns))
    return pd.DataFrame(columns, index=dates)


def _holidays(provider: str, dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Fake, provider-specific non-publication days so the calendars differ."""
    if provider == "ECB":
        mask = ((dates.month == 12) & (dates.day == 25)) | ((dates.month == 1) & (dates.day == 1))
    elif provider == "MAS":
        mask = ((dates.month == 8) & (dates.day == 9)) | ((dates.month == 2) & (dates.day == 5))
    else:
        mask = np.zeros(len(dates), dtype=bool)
    return dates[mask]


def payload_for(rates: pd.DataFrame, params: dict[str, str]) -> list[dict[str, Any]]:
    """Mimic GET /v2/rates: one object per (date, quote), including the prior 'seed' day."""
    provider = params.get("providers", "BLEND").upper()
    start, end = pd.Timestamp(params["from"]), pd.Timestamp(params["to"])
    quotes = params["quotes"].split(",")
    available = rates.index.difference(_holidays(provider, rates.index))
    seed_dates = available[available < start]
    in_range = available[(available >= start) & (available <= end)]
    chosen = list(seed_dates[-1:]) + list(in_range)
    records = []
    for day in chosen:
        for quote in quotes:
            value = round(float(rates.loc[day, quote]), 6)
            records.append({"date": day.date().isoformat(), "base": "USD", "quote": quote, "rate": value})
    return records


class FakeResponse:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        return self._body


class FakeSession:
    """Stands in for requests.Session. Optionally fails first, or always."""

    def __init__(
        self,
        rates: pd.DataFrame,
        *,
        fail_first: int = 0,
        always_fail: bool = False,
        status_on_fail: int | None = None,
        empty_providers: tuple[str, ...] = (),
    ) -> None:
        self.rates = rates
        self.calls: list[dict[str, str]] = []
        self.fail_first = fail_first
        self.always_fail = always_fail
        self.status_on_fail = status_on_fail
        self.empty_providers = empty_providers

    def get(self, url: str, params: dict[str, str] | None = None, timeout: float = 30) -> FakeResponse:
        params = dict(params or {})
        self.calls.append(params)
        should_fail = self.always_fail or len(self.calls) <= self.fail_first
        if should_fail:
            if self.status_on_fail is not None:
                return FakeResponse(self.status_on_fail, {"message": "failure"})
            raise requests.ConnectionError("simulated network failure")
        if params.get("providers", "BLEND").upper() in self.empty_providers:
            return FakeResponse(200, [])
        return FakeResponse(200, payload_for(self.rates, params))


FIXED_NOW = dt.datetime(2026, 12, 14, 12, 0, tzinfo=dt.UTC)
