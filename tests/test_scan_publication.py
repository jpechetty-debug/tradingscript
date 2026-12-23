"""Exercise scan publication and API payloads without a provider or HTTP server."""
from __future__ import annotations

import asyncio
import json
import threading
from datetime import datetime
from types import SimpleNamespace

import pytest
from starlette.requests import Request
from starlette.responses import Response

import server
from core.config import IST, MarketRegimeType
from core.exchange_sessions import daily_session_close
from core.regime import MarketRegime
from core.scan_decisions import ScanTrace, exclude
from core.scan_quality import scan_data_quality
from core.services import ScanOutput


@pytest.fixture
def application(tmp_path, monkeypatch):
    persistence = SimpleNamespace(paths=SimpleNamespace(state_dir=tmp_path))
    app = server.create_app(persistence=persistence, auto_scan=False)
    app.state.runtime = SimpleNamespace(services=object())
    state = app.state.engine
    state.last_scan_time = "2026-10-21T05:29:04Z"
    state.last_candidates = [{"ticker": "OLD", "entry": 100}]
    state.last_portfolio = [{"ticker": "OLD", "entry": 100}]
    state.last_sector_rs = {"OLD_SECTOR": 1.0}
    state.last_regime_info = {"regime": "PANIC", "confidence": .88}
    now = datetime(2026, 10, 21, 16, tzinfo=IST)
    state.last_data_evidence = current_evidence(now, "OLD")
    monkeypatch.setattr(server, "scan_data_quality", lambda evidence, _: scan_data_quality(evidence, now))
    return app


def observed_regime():
    return MarketRegime(MarketRegimeType.RANGE, .5, 18., 1., .55, True)


def current_evidence(clock, *tickers):
    candle = {"source": "fyers", "session": clock.date().isoformat(),
              "completed_at": daily_session_close(clock.date()).isoformat(), "processed": True}
    return {"benchmark": "^NSEI", "candles": {ticker: dict(candle) for ticker in ("^NSEI", *tickers)}}


def read_scan(app):
    return asyncio.run(server.get_scan_results(Request({"type": "http", "app": app}), Response()))


def test_missing_regime_preserves_previous_snapshot_and_reports_failure(application, monkeypatch, tmp_path):
    monkeypatch.setattr(server.svm, "run_scan", lambda **kwargs: ([], [], None))
    events = []

    async def broadcast(event, payload):
        events.append(event)

    monkeypatch.setattr(application.state.broadcaster, "broadcast", broadcast)
    asyncio.run(server._run_scan_task_async(application))
    payload = read_scan(application)
    assert payload["last_scan_time"] == "2026-10-21T05:29:04Z"
    assert payload["regime"]["regime"] == "PANIC"
    assert payload["portfolio"][0]["ticker"] == "OLD"
    assert "benchmark availability" in payload["scan_error"]
    assert not payload["is_scanning"]
    assert events == ["scan_started", "scan_failed"]
    assert not (tmp_path / "latest_scan.json").exists()


def test_serialization_failure_cannot_partially_publish_or_refresh_old_regime(application, monkeypatch):
    monkeypatch.setattr(server.svm, "run_scan", lambda **kwargs: ScanOutput(
        [{"ticker": "NEW", "entry": "invalid"}], [], observed_regime(), sector_rs={"NEW": .2}))
    asyncio.run(server._run_scan_task_async(application))
    payload = read_scan(application)
    assert payload["last_scan_time"] == "2026-10-21T05:29:04Z"
    assert payload["candidates"][0]["ticker"] == "OLD"
    assert payload["regime"]["regime"] == "PANIC"
    assert application.state.engine.last_sector_rs == {"OLD_SECTOR": 1.}
    assert payload["scan_error"] and not payload["is_scanning"]


def test_success_publishes_matching_time_results_and_unvalidated_regime(application, monkeypatch, tmp_path):
    monkeypatch.setattr(server.svm, "run_scan", lambda **kwargs: ScanOutput(
        [{"ticker": "NEW", "entry": 100, "stop": 95, "t1": 110}], [],
        observed_regime(), sector_rs={"NEW": .2},
        data_evidence=current_evidence(datetime(2026, 10, 21, 16, tzinfo=IST), "NEW")))
    asyncio.run(server._run_scan_task_async(application))
    payload = read_scan(application)
    assert payload["last_scan_time"] != "2026-10-21T05:29:04Z"
    assert payload["candidates"][0]["ticker"] == "NEW"
    assert payload["portfolio"] == []
    assert payload["recommendation_state"] == "NO_SETUP"
    assert payload["regime"]["regime"] == "RANGE"
    assert payload["regime"]["confidence_status"] == "HEURISTIC_UNVALIDATED"
    assert payload["scan_error"] is None and not payload["is_scanning"]
    saved = json.loads((tmp_path / "latest_scan.json").read_text())
    assert saved["scan_time"] == payload["last_scan_time"]
    assert saved["regime_info"] == payload["regime"]
    assert saved["sector_rs"] == {"NEW": .2}


def test_candle_evidence_survives_restart_and_is_rechecked_when_read(application, monkeypatch, tmp_path):
    now = datetime(2026, 11, 25, 16, tzinfo=IST)
    monkeypatch.setattr(server, "scan_data_quality", lambda evidence, _: scan_data_quality(evidence, now))
    application.state.engine.last_data_evidence = None
    current = {"source": "fyers", "session": "2026-11-25", "completed_at": "2026-11-25T15:35:00+05:30", "processed": True}
    stale = {**current, "source": "yfinance_cache", "session": "2026-11-23", "completed_at": "2026-11-23T15:35:00+05:30"}
    evidence = {"benchmark": "^NSEI", "candles": {"^NSEI": current, "AAA.NS": stale, "BBB.NS": current}}
    trace = ScanTrace(["AAA.NS", "BBB.NS", "MISSING.NS"])
    exclude(trace.for_symbol("AAA.NS"), "portfolio", "SECTOR_LIMIT", "The sector was full.")
    exclude(trace.for_symbol("MISSING.NS"), "data_quality", "NO_DAILY_DATA", "No daily candles were returned.")
    report = trace.report()
    monkeypatch.setattr(server.svm, "run_scan", lambda **kwargs: ScanOutput(
        [{"ticker": "AAA.NS", "entry": 100}], [{"ticker": "BBB", "entry": 100, "trade_horizon": "INTRADAY"}],
        observed_regime(), sector_rs={"NEW": .2}, data_evidence=evidence, decision_report=report))

    assert read_scan(application)["data_quality"]["status"] == "UNKNOWN"
    assert read_scan(application)["recommendation_state"] == "DATA_UNAVAILABLE"
    assert read_scan(application)["portfolio"] == []
    assert read_scan(application)["decision_report"] is None
    asyncio.run(server._run_scan_task_async(application))
    payload = read_scan(application)
    assert payload["data_quality"]["status"] == "PARTIAL"
    assert payload["data_quality"]["coverage"]["usable"] == 1
    assert payload["candidates"] == []
    assert payload["recommendation_state"] == "PARTIAL_COVERAGE"
    assert payload["portfolio"][0]["daily_candle"] == {**current, "status": "CURRENT"}
    assert payload["decision_report"] == report
    assert json.loads((tmp_path / "latest_scan.json").read_text())["data_evidence"] == evidence

    persistence = SimpleNamespace(
        paths=SimpleNamespace(state_dir=tmp_path), get_killswitch=lambda: False,
    )
    restarted = server.create_app(persistence=persistence, auto_scan=False)
    assert restarted.state.engine.load_persisted_state(persistence)
    assert read_scan(restarted)["data_quality"] == payload["data_quality"]
    assert read_scan(restarted)["decision_report"] == report
    now = datetime(2026, 11, 26, 16, tzinfo=IST)
    assert read_scan(restarted)["data_quality"]["status"] == "STALE"
    assert read_scan(restarted)["recommendation_state"] == "DATA_UNAVAILABLE"
    assert read_scan(restarted)["portfolio"] == []


def test_blocked_scan_replaces_old_picks_and_publishes_unavailable_state(application, monkeypatch, tmp_path):
    evidence = current_evidence(datetime(2026, 10, 19, 16, tzinfo=IST), "OLD")
    monkeypatch.setattr(server.svm, "run_scan", lambda **kwargs: ScanOutput([], [], None, data_evidence=evidence))
    monkeypatch.setattr(server.svm, "get_last_sector_rs", lambda **kwargs: {})
    broadcasts = []

    async def broadcast(event, payload):
        broadcasts.append((event, payload))

    monkeypatch.setattr(application.state.broadcaster, "broadcast", broadcast)
    asyncio.run(server._run_scan_task_async(application))
    payload = read_scan(application)
    assert payload["recommendation_state"] == "DATA_UNAVAILABLE"
    assert payload["scan_error"] is None
    assert payload["portfolio"] == payload["candidates"] == []
    assert payload["regime"] is None
    assert broadcasts[-1][0] == "scan_completed"
    assert broadcasts[-1][1]["recommendation_state"] == "DATA_UNAVAILABLE"
    assert broadcasts[-1][1]["portfolio_count"] == 0
    assert json.loads((tmp_path / "latest_scan.json").read_text())["portfolio"] == []


def test_retrigger_after_failure_can_recover_without_reusing_the_old_regime(application, monkeypatch):
    outputs = iter([((), (), None), ScanOutput([], [], observed_regime(), sector_rs={"NEW": .2})])
    monkeypatch.setattr(server.svm, "run_scan", lambda **kwargs: next(outputs))
    asyncio.run(server._run_scan_task_async(application))
    assert read_scan(application)["scan_error"]
    asyncio.run(server._run_scan_task_async(application))
    payload = read_scan(application)
    assert payload["scan_error"] is None
    assert payload["regime"]["regime"] == "RANGE"
    assert payload["last_scan_time"] != "2026-10-21T05:29:04Z"


def test_cancellation_during_result_formatting_preserves_prior_snapshot(application, monkeypatch):
    real_format = server._format_ticker_result

    def format_and_cancel(value):
        application.state.scan_cancel_event.set()
        return real_format(value)

    monkeypatch.setattr(server, "_format_ticker_result", format_and_cancel)
    monkeypatch.setattr(server.svm, "run_scan", lambda **kwargs: ScanOutput(
        [{"ticker": "NEW", "entry": 100}], [], observed_regime(), sector_rs={"NEW": .2}))
    asyncio.run(server._run_scan_task_async(application))
    assert read_scan(application)["last_scan_time"] == "2026-10-21T05:29:04Z"
    assert "cancelled" in read_scan(application)["scan_error"]


def test_trigger_and_completion_publish_one_new_snapshot(application, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def scan(**kwargs):
        started.set()
        assert release.wait(timeout=2)
        return ScanOutput([], [], observed_regime(), sector_rs={"NEW": .2})

    monkeypatch.setattr(server.svm, "run_scan", scan)

    async def run():
        request = Request({"type": "http", "app": application})
        acknowledged = await server.trigger_scan(request)
        assert acknowledged["status"] == "triggered"
        await asyncio.wait_for(asyncio.to_thread(started.wait, 1), timeout=2)
        try:
            pending = await server.get_scan_results(request, Response())
            assert pending["is_scanning"]
            assert pending["last_scan_time"] == "2026-10-21T05:29:04Z"
            assert (await server.trigger_scan(request))["status"] == "already_running"
        finally:
            release.set()
        await asyncio.wait_for(application.state.scan_task, timeout=3)
        result = await server.get_scan_results(request, Response())
        assert not result["is_scanning"] and result["scan_error"] is None
        assert result["last_scan_time"] != pending["last_scan_time"]
        assert result["regime"]["regime"] == "RANGE"

    asyncio.run(run())
