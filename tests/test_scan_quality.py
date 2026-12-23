from datetime import datetime

import pandas as pd
import pytest

from core.config import IST
from core.exchange_sessions import latest_completed_session
from core.scan_quality import DAILY_REQUESTED_AT, DAILY_SOURCE, collect_data_evidence, scan_data_quality


def local(value):
    return datetime.fromisoformat(value).replace(tzinfo=IST)


@pytest.mark.parametrize(("now", "session"), [
    ("2026-11-23T15:34:59", "2026-11-20"),
    ("2026-11-23T15:35:00", "2026-11-23"),
    ("2026-11-24T18:00:00", "2026-11-23"),
    ("2026-11-25T09:15:00", "2026-11-23"),
    ("2026-11-28T18:00:00", "2026-11-27"),
    ("2026-01-15T18:00:00", "2026-01-14"),
    ("2026-02-01T16:00:00", "2026-02-01"),
    ("2026-11-08T15:29:59", "2026-11-06"),
    ("2026-11-08T15:30:00", "2026-11-08"),
    ("2026-12-07T15:39:59", "2026-12-04"),
    ("2026-12-07T15:40:00", "2026-12-07"),
])
def test_nse_expected_session(now, session):
    assert latest_completed_session(local(now)).date().isoformat() == session


def frame(*dates, source="fyers", requested=None):
    result = pd.DataFrame(
        [[99, 102, 98, 100, 1000]] * len(dates),
        index=pd.DatetimeIndex(dates), columns=["Open", "High", "Low", "Close", "Volume"],
    )
    result.attrs[DAILY_SOURCE] = source
    if requested:
        result.attrs[DAILY_REQUESTED_AT] = local(requested)
    return result


def test_partial_universe_counts_expected_symbols_only_and_keeps_per_candle_source():
    now = local("2026-11-25T16:30")
    feeds = {
        "^NSEI": frame("2026-11-25"),
        "AAA.NS": frame("2026-11-25", source="yfinance"),
        "BBB.NS": frame("2026-11-23", source="yfinance_cache", requested="2026-11-25T10:00"),
        "UNREQUESTED.NS": frame("2026-11-25"),
        "DDD.NS": frame("2026-11-25"),
    }
    prepared = {ticker: df for ticker, df in feeds.items() if ticker != "DDD.NS"}
    evidence = collect_data_evidence(["AAA.NS", "BBB.NS", "CCC.NS", "DDD.NS"], "^NSEI", feeds, prepared, now)
    quality, candles = scan_data_quality(evidence, now)
    assert quality["status"] == "PARTIAL"
    assert quality["benchmark"]["status"] == "CURRENT"
    assert quality["coverage"] == {"requested": 4, "usable": 1, "stale": 1, "missing": 1, "unusable": 1}
    assert candles["AAA"] == {
        "session": "2026-11-25", "completed_at": "2026-11-25T15:35:00+05:30",
        "status": "CURRENT", "source": "yfinance", "processed": True,
    }
    assert candles["BBB"]["source"] == "yfinance_cache"
    assert candles["BBB"]["status"] == "STALE"
    assert "UNREQUESTED" not in candles


def test_cache_fetched_before_close_cannot_use_that_candle_after_close():
    now = local("2026-11-25T16:30")
    cached = frame("2026-11-23", "2026-11-25", source="yfinance_cache", requested="2026-11-25T14:30")
    legacy = frame("2026-11-23", "2026-11-25", source="yfinance_cache")
    fresh = frame("2026-11-23", "2026-11-25", requested="2026-11-25T16:15")
    feeds = {"^NSEI": cached, "AAA.NS": legacy, "BBB.NS": fresh}
    quality, candles = scan_data_quality(collect_data_evidence(["AAA.NS", "BBB.NS"], "^NSEI", feeds, feeds, now), now)
    assert quality["status"] == "STALE"
    assert quality["benchmark"]["session"] == candles["AAA"]["session"] == "2026-11-23"
    assert candles["BBB"]["session"] == "2026-11-25"


def test_partial_or_future_daily_rows_cannot_make_a_prior_session_current():
    before = local("2026-11-25T12:00")
    raw = frame("2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26")
    feeds = {"^NSEI": raw, "AAA.NS": raw}
    evidence = collect_data_evidence(["AAA.NS"], "^NSEI", feeds, feeds, before)
    quality, candles = scan_data_quality(evidence, before)
    assert quality["status"] == "CURRENT"
    assert candles["AAA"]["session"] == "2026-11-23"
    assert scan_data_quality(evidence, local("2026-11-25T15:35"))[0]["status"] == "STALE"
    assert scan_data_quality(evidence, local("2027-02-01T16:00"))[0]["coverage"]["usable"] is None
    assert scan_data_quality(None, before)[0]["status"] == "UNKNOWN"
