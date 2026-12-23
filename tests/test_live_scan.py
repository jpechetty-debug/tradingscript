from datetime import datetime

import pandas as pd

import screener_v14_modular as engine
from core import live_scan
from core.config import CONFIG, IST
from core.runtime_paths import RuntimePaths
from core.scan_quality import DAILY_REQUESTED_AT, DAILY_SOURCE, scan_data_quality
from core.services import PersistenceService


def candle(*dates, request="2026-11-27T16:00", source="fyers"):
    frame = pd.DataFrame([(100, 104, 99, 101, 1_000)] * len(dates), index=pd.DatetimeIndex(dates),
                         columns=["Open", "High", "Low", "Close", "Volume"])
    frame.attrs[DAILY_SOURCE] = source
    frame.attrs[DAILY_REQUESTED_AT] = datetime.fromisoformat(request).replace(tzinfo=IST)
    return frame


def set_clock(monkeypatch, value):
    stamp = datetime.fromisoformat(value).replace(tzinfo=IST)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return stamp.astimezone(tz)

    monkeypatch.setattr(live_scan, "datetime", Clock)
    return stamp


def test_live_scanner_blocks_stale_benchmark_before_regime_scoring_and_signals(monkeypatch, tmp_path):
    now = set_clock(monkeypatch, "2026-11-28T13:30")
    raw = {"^NSEI": candle("2026-11-26"), "FRESH.NS": candle("2026-11-27")}
    data = live_scan.LiveMarketDataService(fetcher=lambda *_: raw)
    persistence = PersistenceService(paths=RuntimePaths.discover(tmp_path))
    bundle = live_scan.configure_live_services(data_service=data, persistence=persistence)

    def unexpected(*args, **kwargs):
        raise AssertionError("Unavailable benchmark reached regime classification")

    monkeypatch.setattr(bundle.scan_service, "_determine_regime", unexpected)
    result = engine.run_scan(tickers=["FRESH.NS"], services=bundle, force_score=True)

    assert tuple(result) == ([], [], None)
    quality, _ = scan_data_quality(result.data_evidence, now)
    assert quality["expected_session"] == "2026-11-27"
    assert quality["benchmark"]["status"] == "STALE"
    events = persistence.db.fetch_paper_events()
    assert [event["event_type"] for event in events] == ["SCAN"]
    assert events[0]["payload"]["regime"] == "DATA_UNAVAILABLE"
    assert events[0]["payload"]["market_date"] is None


def test_live_preparation_excludes_stocks_with_bad_latest_bar_and_predates_closing_auction(monkeypatch):
    now = set_clock(monkeypatch, "2026-11-30T15:34:59")
    recent = ("2026-11-26", "2026-11-27", "2026-11-30")
    current = candle(*recent, request="2026-11-30T14:00")
    bad = current.copy()
    bad.loc["2026-11-27", "High"] = 95.
    premature = candle(*recent, request="2026-11-27T15:34", source="yfinance_cache")
    raw = {"^NSEI": current, "VALID.NS": current, "STALE.NS": candle("2026-11-26"),
           "BAD.NS": bad, "PREMATURE.NS": premature}
    monkeypatch.setattr("core.services.add_indicators", lambda frame, _: frame)
    data = live_scan.LiveMarketDataService(fetcher=lambda *_: raw)
    universe = ["VALID.NS", "STALE.NS", "BAD.NS", "PREMATURE.NS", "MISSING.NS"]

    prepared = data.prepare_scan_data(universe, CONFIG)

    assert set(prepared.processed) == {"^NSEI", "VALID.NS"}
    assert set(prepared.raw_data) == {"^NSEI", "VALID.NS"}
    assert all(frame.index[-1] == pd.Timestamp("2026-11-27") for frame in prepared.processed.values())
    assert prepared.data_exclusions["BAD.NS"][0] == "DAILY_CANDLE_NOT_CURRENT"
    assert prepared.data_exclusions["MISSING.NS"][0] == "NO_DAILY_DATA"
    quality, _ = scan_data_quality(prepared.data_evidence, now)
    assert quality["status"] == "PARTIAL"
    assert quality["coverage"]["usable"] == 1
