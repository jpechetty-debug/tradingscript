"""Summarize the daily candles seen by the scanner, independently of scoring."""
from __future__ import annotations

import math
from collections import Counter
from datetime import datetime
from typing import Any, TypedDict

import pandas as pd

from .config import IST
from .exchange_sessions import calendar_covers, daily_session_close, latest_completed_session

DAILY_SOURCE = "sovereign_daily_source"
DAILY_REQUESTED_AT = "sovereign_daily_requested_at"
_OHLCV = ["Open", "High", "Low", "Close", "Volume"]


class DailyCandle(TypedDict):
    source: str | None
    session: str | None
    completed_at: str | None
    processed: bool


class ScanDataEvidence(TypedDict):
    benchmark: str
    candles: dict[str, DailyCandle]


def _session_dates(index: pd.DatetimeIndex) -> Any:
    return (index.tz_convert(IST) if index.tz is not None else index).date


def _observe_daily_candle(raw: pd.DataFrame | None, prepared: pd.DataFrame | None,
                          observed_at: datetime) -> DailyCandle:
    observation: DailyCandle = dict(source=None, session=None, completed_at=None, processed=False)
    if raw is None:
        return observation
    observation["source"] = raw.attrs.get(DAILY_SOURCE)
    if (raw.empty or not isinstance(raw.index, pd.DatetimeIndex) or raw.index.hasnans
            or not raw.index.is_monotonic_increasing or not raw.index.is_unique
            or not raw.columns.is_unique or not set(_OHLCV).issubset(raw.columns)):
        return observation

    cutoff = observed_at.astimezone(IST)
    requested_at = raw.attrs.get(DAILY_REQUESTED_AT)
    captured = requested_at.astimezone(IST) if isinstance(requested_at, datetime) and requested_at.tzinfo else None
    if captured is not None:
        cutoff = min(cutoff, captured)
    dates = _session_dates(raw.index)
    # Legacy cache files lack a request timestamp. Only an earlier row can
    # establish a completed day when the final cached row might be intraday.
    last_unverified = dates[-1] if observation["source"] == "yfinance_cache" and captured is None else None
    for day, row in zip(reversed(dates), raw[_OHLCV].iloc[::-1].itertuples(index=False, name=None)):
        if day > cutoff.date() or day == last_unverified:
            continue
        close = daily_session_close(day)
        if close is None and (calendar_covers(day) or day == cutoff.date()):
            continue
        if close is not None and close > cutoff:
            continue
        try:
            opening, high, low, ending, volume = map(float, row)
        except (ValueError, TypeError):
            continue
        if not (all(map(math.isfinite, (opening, high, low, ending, volume)))
                and volume >= 0 and 0 < low <= min(opening, ending) <= max(opening, ending) <= high):
            continue
        observation["session"] = day.isoformat()
        observation["completed_at"] = close.isoformat() if close is not None else None
        observation["processed"] = (prepared is not None and isinstance(prepared.index, pd.DatetimeIndex)
                                    and day in _session_dates(prepared.index))
        break
    return observation


def collect_data_evidence(tickers: list[str], benchmark: str, raw: dict[str, pd.DataFrame],
                          prepared: dict[str, pd.DataFrame], observed_at: datetime) -> ScanDataEvidence:
    return {
        "benchmark": benchmark,
        "candles": {
            ticker: _observe_daily_candle(raw.get(ticker), prepared.get(ticker), observed_at)
            for ticker in dict.fromkeys([benchmark, *tickers])
        },
    }


def current_daily_history(raw: pd.DataFrame, expected: datetime, observed_at: datetime) -> pd.DataFrame | None:
    """Require a valid current candle and pass only completed, usable rows to indicators."""
    if not has_current_daily_candle(raw, expected, observed_at):
        return None
    dates = _session_dates(raw.index)
    if len(set(dates)) != len(dates):
        return None
    history = raw.loc[dates <= expected.date()].copy()
    values = history[_OHLCV].apply(pd.to_numeric, errors="coerce")
    prices = values[["Open", "High", "Low", "Close"]]
    usable = (values.abs() < math.inf).all(axis=1) & prices.gt(0).all(axis=1) & values["Volume"].ge(0)
    usable &= values["High"].ge(values[["Open", "Low", "Close"]].max(axis=1))
    usable &= values["Low"].le(values[["Open", "High", "Close"]].min(axis=1))
    trading_dates = pd.Series(
        [not calendar_covers(day) or daily_session_close(day) is not None for day in dates[dates <= expected.date()]],
        index=history.index,
    )
    history = history.loc[usable & trading_dates]
    history[_OHLCV] = values.loc[history.index]
    return history


def has_current_daily_candle(raw: pd.DataFrame, expected: datetime, observed_at: datetime) -> bool:
    return _observe_daily_candle(raw, None, observed_at)["session"] == expected.date().isoformat()


def read_data_evidence(value: Any) -> ScanDataEvidence | None:
    """Older or incomplete snapshots carry no usable coverage evidence."""
    if not isinstance(value, dict):
        return None
    benchmark, candles = value.get("benchmark"), value.get("candles")
    if not isinstance(benchmark, str) or not isinstance(candles, dict) or benchmark not in candles:
        return None
    if any(not isinstance(row, dict) or not {"source", "session", "completed_at", "processed"} <= row.keys()
           for row in candles.values()):
        return None
    return {"benchmark": benchmark, "candles": candles}


def scan_data_quality(evidence: ScanDataEvidence | None, now: datetime) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate the stored observations against the current exchange session."""
    expected = latest_completed_session(now)
    expected_date = expected.date().isoformat() if expected is not None else None
    expected_close = expected.isoformat() if expected is not None else None
    quality: dict[str, Any] = {
        "status": "UNKNOWN",
        "expected_session": expected_date,
        "expected_completed_at": expected_close,
        "benchmark": None,
        "coverage": None,
    }
    if not evidence:
        return quality, {}

    benchmark = evidence["benchmark"]
    candles: dict[str, Any] = {}
    counts: Counter[str] = Counter()
    for symbol, observation in evidence["candles"].items():
        observed = observation["session"]
        if observed is None:
            status = "MISSING"
        elif expected_date is None:
            status = "UNKNOWN"
        elif not isinstance(observed, str):
            status = "UNUSABLE"
        elif observed < expected_date:
            status = "STALE"
        elif observed == expected_date and observation["processed"] is True and observation["completed_at"] == expected_close:
            status = "CURRENT"
        else:
            status = "UNUSABLE"
        candles[symbol.removesuffix(".NS")] = {**observation, "status": status}
        if symbol != benchmark:
            counts[status] += 1
        else:
            quality["benchmark"] = {"symbol": symbol, **observation, "status": status}

    total = sum(counts.values())
    quality["coverage"] = {
        "requested": total, "usable": counts["CURRENT"] if expected_date is not None else None,
        "stale": counts["STALE"], "missing": counts["MISSING"], "unusable": counts["UNUSABLE"],
    }
    if expected_date is not None and quality["benchmark"] is not None:
        benchmark_status = quality["benchmark"]["status"]
        if benchmark_status == "STALE" or (counts["STALE"] and not counts["CURRENT"]):
            quality["status"] = "STALE"
        elif benchmark_status != "CURRENT" or counts["CURRENT"] < total or not total:
            quality["status"] = "PARTIAL"
        else:
            quality["status"] = "CURRENT"
    return quality, candles


def recommendations_available(quality: dict[str, Any]) -> bool:
    benchmark = quality.get("benchmark") or {}
    coverage = quality.get("coverage") or {}
    return benchmark.get("status") == "CURRENT" and (coverage.get("usable") or 0) > 0


def recommendation_state(quality: dict[str, Any], has_picks: bool) -> str:
    if not recommendations_available(quality):
        return "DATA_UNAVAILABLE"
    if quality["status"] != "CURRENT":
        return "PARTIAL_COVERAGE"
    return "PICKS_AVAILABLE" if has_picks else "NO_SETUP"
