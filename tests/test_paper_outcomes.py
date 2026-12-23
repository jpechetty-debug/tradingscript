import asyncio
from dataclasses import replace
from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from core import database
from core.config import CONFIG, IST
from core.database import SqliteDatabase
from core.market_capture import CaptureStore, Observation, report_url
from core.opening_checks import OpenPrice, advance_opening_checks, opening_views, quote_open_prices
from core.paper_ledger import PaperLedger, paper_policy_id
from core.paper_outcomes import advance_paper
from core.paper_reconciliation import paper_release_for, reconcile_paper_day

SIGNAL_DAY = date(2026, 11, 26)
ENTRY_DAY = date(2026, 11, 27)
EXIT_DAY = date(2026, 11, 30)
TICKERS = ("BOTH", "HOLD", "GAP", "SKIP", "NO_BAR", "STALE")
CONFIGURED = replace(CONFIG, SWING_SETUP_ENABLED=True, SWING_MIN_RR=1.5, CAPITAL_INR=1_000_000.,
                     RISK_PER_TRADE_INR=5000., MAX_PORTFOLIO_RISK_INR=30_000., PORTFOLIO_SIZE=6)


def at(day, hour, minute=0):
    return datetime.combine(day, datetime.min.time(), IST).replace(hour=hour, minute=minute)


@pytest.fixture
def clock(monkeypatch):
    class JournalClock(datetime):
        current = at(SIGNAL_DAY, 16)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz) if tz is not None else cls.current.replace(tzinfo=None)

    monkeypatch.setattr(database, "datetime", JournalClock)

    def move(day, hour, minute=0):
        JournalClock.current = at(day, hour, minute)
        return JournalClock.current

    return move


def candle_file(store, day, bars, *, observed_on=None):
    destination = BytesIO()
    with ZipFile(destination, "w") as archive:
        rows = ["TradDt,Sgmt,Src,TckrSymb,SctySrs,ISIN,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol"]
        for ticker, prices in bars.items():
            isin = f"IN{TICKERS.index(ticker):010d}"
            rows.append(f"{day},CM,NSE,{ticker},EQ,{isin},{','.join(str(p) for p in prices)},2000")
        archive.writestr("bhavcopy.csv", "\n".join(rows))
    store.save(Observation(day, "stocks", report_url(day, "stocks"), at(observed_on or day, 17), None, destination.getvalue()))


def signal(ticker, *, reference=100., day=SIGNAL_DAY):
    return SimpleNamespace(
        ticker=ticker, strategy_id="SWING_BREAKOUT_V1", signal_time=day.isoformat(), entry=reference,
        entry_min=98., entry_max=102., stop=95., t1=112., shares=100, time_stop_bars=2,
        direction="LONG", trade_horizon="SWING", probability_status="HEURISTIC_UNVALIDATED",
        prob_win=.7, composite=.8, factors=SimpleNamespace(as_dict=lambda: {}, ic_weights={}), regime="TREND_UP",
        is_held=False, is_watchlist=False,
    )


def scan(ledger, day, results, selected):
    return ledger.record_engine_scan(day.isoformat(), "TREND_UP", results, selected, CONFIGURED)


def test_automatic_fills_rejections_exit_order_and_reconciliation(tmp_path, clock):
    db = SqliteDatabase(tmp_path / "paper.sqlite")
    store = CaptureStore(tmp_path / "market.sqlite")
    ledger = PaperLedger(db)
    advance_paper(db, store, clock(SIGNAL_DAY, 16))
    candle_file(store, SIGNAL_DAY, {ticker: (99, 104, 97, 100) for ticker in TICKERS})

    clock(SIGNAL_DAY, 18)
    results = [signal(ticker, reference=100.3 if ticker == "STALE" else 100.) for ticker in TICKERS]
    origin = scan(ledger, SIGNAL_DAY, results, [item for item in results if item.ticker not in ("BOTH", "SKIP")])
    clock(SIGNAL_DAY, 18, 5)
    promoted = scan(ledger, SIGNAL_DAY, [results[0]], [results[0]])
    assert advance_paper(db, store, clock(ENTRY_DAY, 16, 45))["fills"] == 0

    candle_file(store, ENTRY_DAY, {
        "BOTH": (100, 114, 94, 102), "HOLD": (100, 105, 98, 102), "GAP": (106, 108, 104, 107),
        "SKIP": (100, 104, 99, 103), "STALE": (100, 104, 99, 103),
    })
    now = clock(ENTRY_DAY, 17, 8)
    assert advance_paper(db, store, now) == {"fills": 2, "rejections": 4, "exits": 1, "sessions": 0}
    assert not any(advance_paper(db, store, now).values())
    assert db.count_executed_trades() == 0

    candle_file(store, EXIT_DAY, {"HOLD": (103, 105, 100, 104)})
    now = clock(EXIT_DAY, 17, 7)
    assert advance_paper(db, store, now)["exits"] == 1
    report = reconcile_paper_day(db.db_path, EXIT_DAY, as_of=now)
    trades = {row["ticker"]: row for row in report["trades"]}
    closed = trades["BOTH"]
    assert closed["origin_scan_event_id"] == origin["event_id"]
    assert closed["scan_event_id"] == promoted["event_id"]
    assert closed["valid_scan_link"] and closed["valid_signal_link"]
    assert closed["entry_ts"] == at(ENTRY_DAY, 9, 15).isoformat()
    assert closed["exit_reason"] == "STOP_BOTH_LEVELS_TOUCHED"
    assert closed["exit_price"] == 95
    assert trades["HOLD"]["exit_reason"] == "TIME_STOP"
    for trade in trades.values():
        assert trade["entry_cost_basis"] == trade["exit_cost_basis"] == "MODELED"
        assert trade["round_trip_costs_inr"] == pytest.approx(
            trade["entry_fees_inr"] + trade["entry_slippage_inr"] + trade["exit_fees_inr"] + trade["exit_slippage_inr"])
        assert trade["computed_net_pnl_inr"] == pytest.approx(trade["recorded_net_pnl_inr"])
    assert {row["ticker"]: row["reason"] for row in report["rejections"]} == {
        "GAP": "OPEN_OUTSIDE_ENTRY_PLAN", "SKIP": "NOT_SELECTED", "NO_BAR": "MISSING_OR_AMBIGUOUS_OPEN_CANDLE",
        "STALE": "SIGNAL_CLOSE_UNVERIFIED",
    }
    assert report["summary"]["signals_pending_as_of"] == 0
    assert report["exceptions"] == []
    evidence = report["forward_paper_evidence"]
    baseline = {"paper_policy_id": paper_policy_id(CONFIGURED), "strategy_version": "SWING_BREAKOUT_V1"}
    variant = {**baseline, "paper_policy_id": paper_policy_id(replace(CONFIGURED, SWING_BREAKOUT_RVOL=1.30))}
    assert evidence["qualified_closed_trades"] == 2
    assert paper_release_for(evidence, baseline)["state"] == "PAPER_EVIDENCE_MET"
    assert paper_release_for(evidence, variant)["state"] == "PAPER_ONLY"
    assert paper_release_for(evidence, {**baseline, "strategy_version": "SWING_PULLBACK_V1"})["state"] == "PAPER_ONLY"


def test_prior_signals_get_explicit_disposition_and_archived_entries_never_fill(tmp_path, clock):
    db = SqliteDatabase(tmp_path / "paper.sqlite")
    store = CaptureStore(tmp_path / "market.sqlite")
    ledger = PaperLedger(db)
    db.append_paper_event("unlinked-legacy", "SIGNAL", {"ticker": "OLD", "signal_date": "2026-11-25"})
    advance_paper(db, store, clock(SIGNAL_DAY, 17))
    clock(SIGNAL_DAY, 18)
    new = signal("HOLD")
    scan(ledger, SIGNAL_DAY, [new], [new])
    clock(ENTRY_DAY, 17)
    scan(ledger, ENTRY_DAY, [], [])
    assert not advance_paper(db, store, clock(ENTRY_DAY, 23, 50))["rejections"]

    candle_file(store, ENTRY_DAY, {"HOLD": (100, 104, 98, 102)}, observed_on=EXIT_DAY)
    assert advance_paper(db, store, clock(EXIT_DAY, 18))["rejections"] == 1
    report = reconcile_paper_day(db.db_path, EXIT_DAY, as_of=clock(EXIT_DAY, 19))
    assert report["trades"] == []
    assert {row["reason"] for row in report["rejections"]} == {"NO_TIMELY_OPEN_CANDLE", "RECORDED_BEFORE_AUTOMATION"}
    assert report["paper_sessions"][1]["status"] == "ZERO_SIGNALS"
    assert report["summary"]["signals_pending_as_of"] == 0
    assert all(datetime.fromisoformat(row["recorded_at"]).utcoffset() == timezone.utc.utcoffset(None)
               for row in report["rejections"])


def test_weekend_scan_qualifies_when_recorded_before_next_open(tmp_path, clock):
    db = SqliteDatabase(tmp_path / "paper.sqlite")
    store = CaptureStore(tmp_path / "market.sqlite")
    advance_paper(db, store, clock(ENTRY_DAY, 16))
    candle_file(store, ENTRY_DAY, {"BOTH": (99, 104, 97, 100)})
    sunday = date(2026, 11, 29)
    clock(sunday, 10)
    result = signal("BOTH", day=ENTRY_DAY)
    scan(PaperLedger(db), ENTRY_DAY, [result], [result])

    candle_file(store, EXIT_DAY, {"BOTH": (100, 114, 99, 112)})
    now = clock(EXIT_DAY, 17, 10)
    assert advance_paper(db, store, now)["exits"] == 1
    report = reconcile_paper_day(db.db_path, EXIT_DAY, as_of=now)
    assert report["trades"][0]["qualifies_for_forward_release"]
    assert "SIGNAL_OBSERVED_AFTER_MARKET_DATE" not in report["summary"]["exception_counts"]


def test_opening_range_gate_is_visible_through_the_api_and_records_late_official_evidence(tmp_path, clock, monkeypatch):
    from starlette.requests import Request
    from starlette.responses import Response
    import server

    db = SqliteDatabase(tmp_path / "paper.sqlite")
    store = CaptureStore(tmp_path / "market.sqlite")
    ledger = PaperLedger(db)
    clock(SIGNAL_DAY, 18)
    rows = [signal(ticker) for ticker in ("BOTH", "GAP", "SKIP")]
    scan_id = scan(ledger, SIGNAL_DAY, rows, rows)["event_id"]

    class MarketClock(datetime):
        current = at(ENTRY_DAY, 8, 50)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    def view(hour, minute):
        MarketClock.current = clock(ENTRY_DAY, hour, minute)
        return MarketClock.current

    monkeypatch.setattr(server, "datetime", MarketClock)
    app = server.create_app(persistence=SimpleNamespace(db=db, paths=SimpleNamespace(state_dir=Path(tmp_path))), auto_scan=False)
    state = app.state.engine
    state.last_candidates = [vars(item) for item in rows]
    state.last_portfolio = state.last_candidates.copy()
    state.last_paper_scan_id = scan_id
    state.last_scan_time = at(SIGNAL_DAY, 18).isoformat()
    current = {"session": str(SIGNAL_DAY), "source": "fyers", "completed_at": at(SIGNAL_DAY, 15, 35).isoformat(), "processed": True}
    state.last_data_evidence = {"benchmark": "^NSEI", "candles": dict.fromkeys(["^NSEI", "BOTH", "GAP", "SKIP"], current)}

    def api():
        return asyncio.run(server.get_scan_results(Request({"type": "http", "app": app}), Response()))

    assert api()["portfolio"] == []
    assert api()["recommendation_state"] == "NO_ACTIVE_PICKS"
    assert {item["state"] for item in api()["opening_checks"]} == {"WAITING_FOR_OPEN"}
    live = view(9, 17)
    calls = []

    def quotes(names, day, config):
        calls.append(names)
        return {"BOTH": OpenPrice(98., day, live, "FYERS_QUOTES"), "GAP": OpenPrice(103., day, live, "FYERS_QUOTES")}

    assert advance_opening_checks(db, store, live, CONFIGURED, fetch=quotes) == 2
    assert calls == [{"BOTH": "NSE:BOTH-EQ", "GAP": "NSE:GAP-EQ", "SKIP": "NSE:SKIP-EQ"}]
    running = api()
    assert running["portfolio"] == running["candidates"] == []
    assert running["forward_paper_evidence"]["qualified_closed_trades"] == 0
    assert running["opening_checks"][0]["paper_release"]["state"] == "PAPER_ONLY"
    policy = paper_policy_id(CONFIGURED)
    monkeypatch.setattr(server, "current_forward_paper_evidence", lambda *_: {
        "minimum_closed_trades": 1, "qualified_closed_trades": 1, "by_policy": {policy: {"SWING_BREAKOUT_V1": 1}},
    })
    running = api()
    assert [item["ticker"] for item in running["candidates"]] == ["BOTH"]
    assert [item["ticker"] for item in running["portfolio"]] == ["BOTH"]
    assert running["recommendation_state"] == "PICKS_AVAILABLE"
    checks = {item["ticker"]: item for item in running["opening_checks"]}
    assert checks["BOTH"]["state"] == "OPEN_IN_RANGE"
    assert checks["BOTH"]["expires_at"] == at(ENTRY_DAY, 9, 20).isoformat()
    assert checks["GAP"]["state"] == "EXPIRED" and checks["GAP"]["reason"] == "OPEN_ABOVE_RANGE"
    assert checks["SKIP"]["state"] == "AWAITING_OPEN_PRICE"

    expired = view(9, 20)
    assert advance_opening_checks(db, store, expired, CONFIGURED, fetch=quotes) == 1
    assert api()["portfolio"] == []
    assert {item["reason"] for item in api()["opening_checks"]} == {"OPEN_WINDOW_ENDED", "OPEN_ABOVE_RANGE", "OPEN_PRICE_UNAVAILABLE"}
    assert len(calls) == 1

    candle_file(store, ENTRY_DAY, {"BOTH": (98, 105, 96, 102), "GAP": (103, 107, 100, 104), "SKIP": (96, 105, 95, 103)})
    evening = view(17, 5)
    assert advance_opening_checks(db, store, evening, CONFIGURED, fetch=quotes) == 3
    assert advance_opening_checks(db, store, evening, CONFIGURED, fetch=quotes) == 0
    late = opening_views(db, scan_id, evening)[("SKIP", "SWING_BREAKOUT_V1")]
    assert late["state"] == "EXPIRED" and late["reason"] == "OPEN_BELOW_RANGE" and late["opening_price"] == 96
    assert api()["portfolio"] == []
    report = reconcile_paper_day(db.db_path, ENTRY_DAY, as_of=evening)
    assert len(report["opening_checks"]) == 6
    assert not any(issue["code"] == "OPEN_CHECK_SCAN_LINK_INVALID" for issue in report["exceptions"])


def test_quotes_reject_wrong_session_preopen_and_missing_volume():
    symbol = "NSE:HOLD-EQ"
    received = at(ENTRY_DAY, 9, 15)
    quote = {"s": "ok", "n": symbol, "v": {"symbol": symbol, "tt": int(at(ENTRY_DAY, 0).timestamp()),
                                          "open_price": 100., "volume": 2000}}
    payload = {"s": "ok", "d": [quote]}
    assert quote_open_prices(payload, {"HOLD": symbol}, ENTRY_DAY, received)["HOLD"].price == 100
    assert not quote_open_prices(payload, {"HOLD": symbol}, ENTRY_DAY, at(ENTRY_DAY, 9, 14))
    assert not quote_open_prices(payload, {"HOLD": symbol}, ENTRY_DAY, at(ENTRY_DAY, 9, 20))
    quote["v"]["tt"] = int(at(SIGNAL_DAY, 0).timestamp())
    assert not quote_open_prices(payload, {"HOLD": symbol}, ENTRY_DAY, received)
    quote["v"].update(tt=int(at(ENTRY_DAY, 0).timestamp()), volume=0)
    assert not quote_open_prices(payload, {"HOLD": symbol}, ENTRY_DAY, received)
