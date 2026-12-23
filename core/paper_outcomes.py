"""Prospective, journal-only swing outcomes from official NSE daily candles."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime, time, timedelta
import math
from typing import Any, Callable, Iterator

from .backtest import SWING_COST_MODEL, TransactionCostModel
from .config import IST
from .database import SqliteDatabase
from .exchange_sessions import calendar_covers, daily_session_close
from .market_capture import CaptureStore, Observation, parse_report, session_open

AUTOMATION_ID = "paper-automation:nse-daily-v1"
MODE = "NSE_DAILY_PAPER_V1"
EQUITY_SERIES = {"EQ", "BE", "BZ", "RR"}


def next_session(day: date) -> date | None:
    day += timedelta(days=1)
    while calendar_covers(day):
        if daily_session_close(day) is not None:
            return day
        day += timedelta(days=1)
    return None


def market_day(value: Any) -> date | None:
    try:
        return datetime.fromisoformat(value).date() if isinstance(value, str) else None
    except ValueError:
        return None


def observed(event: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(event["recorded_at"]).astimezone(IST)


def cost_fields(model: TransactionCostModel, price: float, shares: int, buying: bool) -> dict[str, Any]:
    slippage = price * shares * model.slippage_pct
    rate = model.entry_cost_pct() if buying else model.exit_cost_pct()
    total = price * shares * rate + model.commission_inr
    return {"fees_inr": total - slippage, "slippage_inr": slippage, "cost_basis": "MODELED"}


def all_events(db: SqliteDatabase) -> Iterator[dict[str, Any]]:
    last = 0
    while batch := db.fetch_paper_events(after=last):
        yield from batch
        last = batch[-1]["sequence"]


def candle_rows(report: Observation | None) -> list[dict[str, Any]]:
    if report is None:
        return []
    rows = parse_report(report.session, report.kind, report.payload)
    return rows.loc[rows["Series"].isin(EQUITY_SERIES) & (rows["Volume"] > 0)].to_dict("records")


def provenance(report: Observation) -> dict[str, Any]:
    return {"price_source": report.source, "price_sha256": report.digest,
            "price_received_at": report.received_at.isoformat(), "price_capture_timely": report.timely}


def links_for(signals: list[dict[str, Any]], scans: list[dict[str, Any]]) -> dict[str, list[tuple[dict, dict]]]:
    known = {event["event_id"]: event for event in signals}
    linked: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for scan in scans:
        declared = scan["payload"].get("signal_links")
        for link in declared if isinstance(declared, list) else []:
            if not isinstance(link, dict) or not all(isinstance(link.get(k), bool) for k in ("selected", "watchlist")):
                continue
            signal = known.get(link.get("signal_event_id"))
            if signal and signal["sequence"] < scan["sequence"]:
                linked[signal["event_id"]].append((scan, link))
    return linked


def entry_observation(signal: dict[str, Any], links: list[tuple[dict, dict]], day: date) -> tuple[str | None, str | None]:
    """Choose the earliest selected scan with a completed candle and a prospective order."""
    payload = signal["payload"]
    origin = payload.get("scan_event_id")
    source = market_day(payload.get("signal_time", payload.get("signal_date")))
    close = daily_session_close(source) if source else None
    if not links:
        return origin, "NO_LINKED_SCAN"
    eligible = [(scan, link) for scan, link in links if close is not None
                and market_day(scan["payload"].get("market_date")) == source
                and close <= observed(signal) <= observed(scan) < session_open(day)]
    if not eligible:
        return origin, "SCAN_NOT_PROSPECTIVE_OR_UNVERIFIED"
    selected = next((scan for scan, link in eligible if link["selected"] and not link["watchlist"]), None)
    if selected is None:
        return eligible[0][0]["event_id"], "WATCHLIST_ONLY" if all(link["watchlist"] for _, link in eligible) else "NOT_SELECTED"
    if payload.get("trade_horizon") != "SWING" or payload.get("direction") != "LONG" or payload.get("entry_bound") is None:
        return selected["event_id"], "NO_SUPPORTED_NEXT_OPEN_PLAN"
    return selected["event_id"], None


def closing_result(position: dict[str, Any], candle: dict[str, Any], *, at_open: bool) -> tuple[float, str] | None:
    stop, target = position["stop_loss"], position["target"]
    if at_open:
        opening = candle["Open"]
        return (opening, "STOP_GAP") if opening <= stop else (opening, "TARGET_GAP") if opening >= target else None
    if candle["Low"] <= stop:
        return stop, "STOP_BOTH_LEVELS_TOUCHED" if candle["High"] >= target else "STOP"
    if candle["High"] >= target:
        return target, "TARGET"
    if position["bars_held"] + 1 >= position["time_stop_bars"]:
        return candle["Close"], "TIME_STOP"
    return None


def write_exit(db: SqliteDatabase, position: dict[str, Any], price: float, reason: str, stamp: datetime,
               report: Observation, at_open: bool) -> None:
    shares, entry = position["shares"], position["entry_price"]
    charges = cost_fields(TransactionCostModel(**position["cost_model"]), price, shares, buying=False)
    costs = position["fees_inr"] + position["slippage_inr"] + charges["fees_inr"] + charges["slippage_inr"]
    net = (price - entry) * shares - costs
    db.append_paper_event(f"exit:{position['trade_id']}", "PAPER_EXIT", {
        **{key: position[key] for key in ("trade_id", "ticker", "strategy_version", "signal_event_id", "scan_event_id",
                                         "origin_scan_event_id", "source", "mode")},
        **charges, **provenance(report), "exit_ts": stamp.isoformat(), "exit_price": price, "exit_reason": reason,
        "timestamp_basis": "SESSION_OPEN" if at_open else "DAILY_CANDLE",
        "costs": costs, "net_pnl": net, "realised_r": net / ((entry - position["stop_loss"]) * shares),
    })


def prepare_fill(signal: dict[str, Any], base: dict[str, Any], candle: dict[str, Any],
                 open_book: dict[str, dict], day: date, report: Observation) -> tuple[dict[str, Any] | None, str]:
    payload, price = signal["payload"], candle["Open"]
    settings = payload.get("parameters") or {}
    try:
        lower, upper = map(float, payload["entry_bound"])
        stop, target = float(payload["stop"]), float(payload["target"])
        capital, risk_budget = float(settings["CAPITAL_INR"]), float(settings["MAX_PORTFOLIO_RISK_INR"])
        proposal, holding = int(payload["shares"]), int(payload["time_stop_bars"])
        slots = int(settings["PORTFOLIO_SIZE"])
        per_trade, fraction = float(settings["RISK_PER_TRADE_INR"]), float(settings["SWING_RISK_FRACTION"])
        max_exposure, min_rr = float(settings["SWING_MAX_EXPOSURE_FRACTION"]), float(settings["SWING_MIN_RR"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, "INVALID_ENTRY_PLAN"
    if (not all(math.isfinite(n) and n > 0 for n in (lower, upper, stop, target, capital, risk_budget, slots, holding,
                                                       per_trade, fraction, max_exposure, min_rr, proposal))
            or lower > upper or stop >= target):
        return None, "INVALID_ENTRY_PLAN"
    if not lower <= price <= upper or not stop < price < target or (target - price) / (price - stop) < min_rr:
        return None, "OPEN_OUTSIDE_ENTRY_PLAN"
    if any(item["isin"] == candle["ISIN Code"] for item in open_book.values()):
        return None, "POSITION_ALREADY_OPEN"
    if len(open_book) >= slots:
        return None, "PORTFOLIO_SLOTS_FULL"
    committed_cash = sum(item["entry_price"] * item["shares"] + item["fees_inr"] + item["slippage_inr"]
                         for item in open_book.values())
    committed_risk = sum((item["entry_price"] - item["stop_loss"]) * item["shares"] for item in open_book.values())
    model = SWING_COST_MODEL
    shares = min(proposal, int(min(per_trade, capital * fraction, risk_budget - committed_risk) / (price - stop)),
                 int(capital * max_exposure / price),
                 int((capital - committed_cash - model.commission_inr) / (price * (1 + model.entry_cost_pct()))))
    if shares <= 0:
        return None, "PORTFOLIO_BUDGET_EXHAUSTED"
    trade_id = f"auto-paper:{signal['event_id']}"
    return {**base, **cost_fields(model, price, shares, buying=True), **provenance(report),
            "trade_id": trade_id, "direction": "LONG", "trade_horizon": "SWING", "entry_price": price,
            "entry_ts": session_open(day).isoformat(), "timestamp_basis": "SESSION_OPEN",
            "stop_loss": stop, "target": target, "shares": shares, "time_stop_bars": holding,
            "entry_bound": [lower, upper], "isin": candle["ISIN Code"], "series": candle["Series"],
            "cost_model": asdict(model)}, ""


def advance_paper(db: SqliteDatabase, capture: CaptureStore, now: datetime) -> dict[str, int]:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Paper processing requires an offset-aware clock")
    now = now.astimezone(IST)
    today = now.date()
    totals = {"fills": 0, "rejections": 0, "exits": 0, "sessions": 0}
    if not calendar_covers(today):
        return totals
    with db.get_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        activated = db.get_paper_event(AUTOMATION_ID)
        if activated is None:
            activated = db.append_paper_event(AUTOMATION_ID, "PAPER_AUTOMATION", {"mode": MODE, "first_session": today.isoformat()})
        events = [event for event in all_events(db) if observed(event) <= now or event["event_id"] == AUTOMATION_ID]
        signals = [event for event in events if event["event_type"] == "SIGNAL"
                   and event["payload"].get("source") not in ("EXECUTED", "REPLAY")
                   and event["payload"].get("mode") not in ("REPLAY", "HISTORICAL_REPLAY")]
        scans = [event for event in events if event["event_type"] == "SCAN"]
        links = links_for(signals, scans)
        outcomes = {event["payload"].get("signal_event_id") for event in events
                    if event["event_type"] in ("PAPER_FILL", "PAPER_REJECTION")}
        fills = {event["payload"]["trade_id"]: event["payload"] for event in events
                 if event["event_type"] == "PAPER_FILL" and event["payload"].get("mode") == MODE}
        exits = {event["payload"].get("trade_id") for event in events if event["event_type"] == "PAPER_EXIT"}
        book = {key: dict(value, bars_held=0, last_check="") for key, value in fills.items() if key not in exits}
        for event in events:
            mark = event["payload"]
            if event["event_type"] in ("PAPER_MARK", "PAPER_POSITION_GAP") and mark.get("trade_id") in book:
                book[mark["trade_id"]].update(bars_held=mark["bars_held"], last_check=mark["market_date"])
        sessions = {event["payload"]["market_date"] for event in events if event["event_type"] == "PAPER_SESSION"}
        orders: dict[date, list[tuple[dict, dict, str | None]]] = defaultdict(list)

        def reject(base: dict, reason: str, day: date | None = None) -> None:
            db.append_paper_event(f"reject:auto-paper:{base['signal_event_id']}", "PAPER_REJECTION",
                                  {**base, "reason": reason, "entry_session": day.isoformat() if day else None})
            totals["rejections"] += 1

        for signal in signals:
            identity = signal["event_id"]
            if identity in outcomes:
                continue
            payload = signal["payload"]
            origin = payload.get("scan_event_id")
            base = {"signal_event_id": identity, "scan_event_id": origin, "origin_scan_event_id": origin,
                    "ticker": str(payload.get("ticker") or "").upper().removesuffix(".NS"),
                    "strategy_version": payload.get("strategy_version") or payload.get("strategy_id"),
                    "mode": MODE, "source": "SIMULATED"}
            if signal["sequence"] < activated["sequence"]:
                reject(base, "RECORDED_BEFORE_AUTOMATION")
                continue
            label = market_day(payload.get("signal_time", payload.get("signal_date")))
            day = next_session(label or observed(signal).date())
            if day is None:
                reject(base, "NEXT_EXCHANGE_SESSION_UNKNOWN")
                continue
            if observed(signal) >= session_open(day):
                reject(base, "NEXT_OPEN_ALREADY_PASSED", day)
                continue
            scan_id, reason = entry_observation(signal, links[identity], day)
            orders[day].append((signal, dict(base, scan_event_id=scan_id), reason))

        first = date.fromisoformat(activated["payload"]["first_session"])
        while first <= today:
            close = daily_session_close(first)
            if close is not None and close <= now:
                _process_session(db, capture, first, close, now, book, orders.get(first, []), totals, reject)
                if first < today and first.isoformat() not in sessions:
                    _record_session(db, first, scans)
                    totals["sessions"] += 1
            first += timedelta(days=1)
    return totals


def _process_session(db: SqliteDatabase, capture: CaptureStore, day: date, close: datetime, now: datetime,
                     book: dict[str, dict], orders: list[tuple[dict, dict, str | None]],
                     totals: dict[str, int], reject: Callable[[dict, str, date], None]) -> None:
    day_key = day.isoformat()
    active = {key: pos for key, pos in book.items() if pos["entry_ts"][:10] <= day_key and pos["last_check"] < day_key}
    if not active and not orders:
        return
    archive = capture.get(day, "stocks")
    report = archive if archive is not None and archive.received_at <= now else None
    if report is None and now <= datetime.combine(day, time(23, 59), IST):
        return  # The same-day capture job can still retry.
    rows = candle_rows(report)
    by_symbol, by_isin = defaultdict(list), defaultdict(list)
    for row in rows:
        by_symbol[row["Symbol"]].append(row)
        by_isin[row["ISIN Code"]].append(row)
    held_candles = {key: by_isin[pos["isin"]][0] for key, pos in active.items() if len(by_isin[pos["isin"]]) == 1}

    for key, position in list(active.items()):
        if key in held_candles and report is not None:
            result = closing_result(position, held_candles[key], at_open=True)
            if result:
                write_exit(db, position, *result, session_open(day), report, at_open=True)
                book.pop(key)
                active.pop(key)
                totals["exits"] += 1

    prior_candles: dict[date, tuple[Observation | None, list[dict[str, Any]]]] = {}
    for signal, base, reason in orders:
        candles = by_symbol[base["ticker"]]
        if report is not None:
            base = {**base, **provenance(report), "opening_price": candles[0]["Open"] if len(candles) == 1 else None}
        reason = reason or ("NO_TIMELY_OPEN_CANDLE" if report is None or not report.timely else
                            "MISSING_OR_AMBIGUOUS_OPEN_CANDLE" if len(candles) != 1 else None)
        if reason is not None or report is None:
            reject(base, reason or "NO_TIMELY_OPEN_CANDLE", day)
            continue
        label = market_day(signal["payload"].get("signal_time"))
        reference = signal["payload"].get("entry_reference")
        if label is not None and label not in prior_candles:
            previous = capture.get(label, "stocks")
            prior_candles[label] = previous, candle_rows(previous) if previous and previous.timely else []
        previous, rows_at_signal = prior_candles.get(label, (None, [])) if label is not None else (None, [])
        matches = [row for row in rows_at_signal if row["Symbol"] == base["ticker"]
                   and row["ISIN Code"] == candles[0]["ISIN Code"]]
        if (previous is None or len(matches) != 1 or not isinstance(reference, (int, float)) or
                not math.isclose(matches[0]["Close"], reference, abs_tol=.02, rel_tol=0)):
            reject(base, "SIGNAL_CLOSE_UNVERIFIED", day)
            continue
        base["signal_close_evidence"] = {"close": matches[0]["Close"], **provenance(previous)}
        opening_book = {key: pos for key, pos in book.items() if pos["entry_ts"][:10] <= day_key}
        fill, reason = prepare_fill(signal, base, candles[0], opening_book, day, report)
        if fill is None:
            reject(base, reason, day)
            continue
        key = fill["trade_id"]
        db.append_paper_event(f"fill:{key}", "PAPER_FILL", fill)
        active[key] = book[key] = dict(fill, bars_held=0, last_check="")
        held_candles[key] = candles[0]
        totals["fills"] += 1

    for key, position in active.items():
        candle = held_candles.get(key)
        evidence = provenance(report) if report is not None else {}
        check = {"trade_id": key, "ticker": position["ticker"], "signal_event_id": position["signal_event_id"],
                 "scan_event_id": position["scan_event_id"], "market_date": day_key, "mode": MODE, **evidence}
        result = closing_result(position, candle, at_open=False) if candle is not None else None
        if result and report is not None:
            write_exit(db, position, *result, close, report, at_open=False)
            book.pop(key)
            totals["exits"] += 1
        else:
            position["bars_held"] += int(candle is not None)
            position["last_check"] = day_key
            db.append_paper_event(f"check:{key}:{day_key}", "PAPER_MARK" if candle is not None else "PAPER_POSITION_GAP",
                                  {**check, "bars_held": position["bars_held"],
                                   "close": candle["Close"] if candle is not None else None})


def _record_session(db: SqliteDatabase, day: date, scans: list[dict[str, Any]]) -> None:
    keyed = [scan for scan in scans if observed(scan).date() == day]
    close = daily_session_close(day)
    valid = [scan for scan in keyed if close is not None and observed(scan) >= close
             and market_day(scan["payload"].get("market_date")) == day]
    status = ("SIGNALS_RECORDED" if any(scan["payload"]["qualified_signals"] for scan in valid) else
              "ZERO_SIGNALS" if valid else "SCAN_SESSION_UNVERIFIED" if keyed else "NO_SCAN_RECORDED")
    db.append_paper_event(f"paper-session:{day}", "PAPER_SESSION", {
        "market_date": day.isoformat(), "mode": MODE, "status": status,
        "scan_event_ids": [scan["event_id"] for scan in keyed],
        "qualified_signals": sum(scan["payload"]["qualified_signals"] for scan in valid) if valid else None,
    })
