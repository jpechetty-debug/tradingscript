"""Check selected swing plans against dated NSE opening prices."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import logging
import math
from typing import Any, Callable

import requests

from .config import IST, SystemConfig, get_secret_value
from .database import SqliteDatabase
from .exchange_sessions import daily_session_close, latest_completed_session
from .market_capture import CaptureStore, parse_report, session_open
from .paper_outcomes import all_events, candle_rows, entry_observation, links_for, market_day, next_session, observed
from .scan_decisions import symbol_key

log = logging.getLogger(__name__)
OPEN_CHECK_WINDOW = timedelta(minutes=5)
QUOTES_URL = "https://api-t1.fyers.in/data/quotes"
KIND = "PICK_OPEN_CHECK"


@dataclass(frozen=True)
class OpenPrice:
    price: float
    session: date
    received_at: datetime
    source: str
    sha256: str | None = None


def quote_open_prices(payload: Any, names: dict[str, str], day: date, received: datetime) -> dict[str, OpenPrice]:
    """Use the FYERS session label and the actual receipt time."""
    if not isinstance(payload, dict) or payload.get("s") != "ok" or not isinstance(payload.get("d"), list):
        return {}
    if not session_open(day) <= received < session_open(day) + OPEN_CHECK_WINDOW:
        return {}
    expected = {name: ticker for ticker, name in names.items()}
    quotes: dict[str, OpenPrice] = {}
    ambiguous: set[str] = set()
    for item in payload["d"]:
        if not isinstance(item, dict) or item.get("s") != "ok":
            continue
        ticker, fields = expected.get(str(item.get("n"))), item.get("v")
        if ticker is None or not isinstance(fields, dict) or fields.get("symbol") != item["n"]:
            continue
        try:
            session = datetime.fromtimestamp(int(fields["tt"]), IST).date()
            raw_price, volume = fields["open_price"], fields["volume"]
            price = float(raw_price)
        except (ValueError, TypeError, KeyError, OverflowError, OSError):
            continue
        if (session != day or isinstance(raw_price, bool) or not math.isfinite(price) or price <= 0
                or not isinstance(volume, (int, float)) or isinstance(volume, bool) or not math.isfinite(volume) or volume <= 0):
            continue
        if ticker in quotes:
            ambiguous.add(ticker)
        quotes[ticker] = OpenPrice(price, day, received, "FYERS_QUOTES")
    return {ticker: quote for ticker, quote in quotes.items() if ticker not in ambiguous}


def fetch_fyers_opens(names: dict[str, str], day: date, config: SystemConfig) -> dict[str, OpenPrice]:
    settings = config.as_market_data()
    if not settings.use_fyers or not settings.fyers_client_id or not settings.fyers_access_token:
        return {}
    auth = f"{get_secret_value(settings.fyers_client_id)}:{get_secret_value(settings.fyers_access_token)}"
    quotes: dict[str, OpenPrice] = {}
    symbols = list(names)
    for offset in range(0, len(symbols), 50):
        batch = {ticker: names[ticker] for ticker in symbols[offset:offset + 50]}
        try:
            response = requests.get(QUOTES_URL, params={"symbols": ",".join(batch.values())},
                                    headers={"Authorization": auth, "Accept": "application/json"}, timeout=(4, 8))
            if response.status_code != 200:
                log.warning("Opening quote provider returned HTTP %s.", response.status_code)
                break
            quotes.update(quote_open_prices(response.json(), batch, day, datetime.now(IST)))
        except (requests.RequestException, ValueError):
            log.warning("Opening quote provider was unavailable.")
    return quotes


def _levels(payload: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bounds = payload.get("entry_bound")
    if not isinstance(bounds, list) or len(bounds) != 2:
        return None
    entries = [bounds[0], bounds[1], payload.get("stop"), payload.get("target")]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in entries):
        return None
    lower, upper, stop, target = map(float, entries)
    return (lower, upper, stop, target) if 0 < stop < lower <= upper < target else None


def _plan(signal: dict[str, Any], scan_id: str) -> dict[str, Any] | None:
    payload = signal["payload"]
    source_day = market_day(payload.get("signal_time"))
    day = next_session(source_day) if source_day is not None else None
    levels = _levels(payload)
    if (day is None or levels is None or payload.get("direction") != "LONG" or payload.get("trade_horizon") != "SWING"
            or not isinstance(payload.get("ticker"), str) or not isinstance(payload.get("strategy_version"), str)):
        return None
    lower, upper, stop, target = levels
    opens_at = session_open(day)
    return {"ticker": symbol_key(payload["ticker"]), "strategy_version": payload["strategy_version"],
            "signal_event_id": signal["event_id"], "scan_event_id": scan_id,
            "origin_scan_event_id": payload.get("scan_event_id"), "entry_session": day.isoformat(),
            "paper_policy_id": payload.get("paper_policy_id"),
            "entry_min": lower, "entry_max": upper, "stop": stop, "target": target,
            "opens_at": opens_at.isoformat(), "expires_at": (opens_at + OPEN_CHECK_WINDOW).isoformat()}


def _price_reason(plan: dict[str, Any], price: float) -> str:
    if price < plan["entry_min"]:
        return "OPEN_BELOW_RANGE"
    if price > plan["entry_max"]:
        return "OPEN_ABOVE_RANGE"
    return "OPEN_IN_RANGE"


def _event_id(signal_id: str, official: bool = False) -> str:
    return f"{'official-open' if official else 'opening'}:{signal_id}"


def _due_plans(db: SqliteDatabase, day: date, now: datetime) -> list[dict[str, Any]]:
    events = [event for event in all_events(db) if observed(event) <= now]
    signals = [event for event in events if event["event_type"] == "SIGNAL"
               and (label := market_day(event["payload"].get("signal_time"))) is not None and next_session(label) == day]
    scans = [event for event in events if event["event_type"] == "SCAN"]
    links = links_for(signals, scans)
    plans = []
    for signal in signals:
        scan_id, reason = entry_observation(signal, links[signal["event_id"]], day)
        if scan_id is not None and reason is None and (plan := _plan(signal, scan_id)) is not None:
            plans.append(plan)
    return plans


def _official_prices(store: CaptureStore, day: date, now: datetime) -> dict[str, OpenPrice]:
    report = store.get(day, "stocks")
    if report is None or report.received_at > now:
        return {}
    prices: dict[str, OpenPrice] = {}
    ambiguous: set[str] = set()
    for row in candle_rows(report):
        ticker = row["Symbol"]
        if ticker in prices:
            ambiguous.add(ticker)
        prices[ticker] = OpenPrice(float(row["Open"]), day, report.received_at, report.source, report.digest)
    return {ticker: price for ticker, price in prices.items() if ticker not in ambiguous}


def _save_check(db: SqliteDatabase, plan: dict[str, Any], price: OpenPrice | None, *, official: bool = False) -> int:
    event_id = _event_id(plan["signal_event_id"], official)
    with db.get_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if db.get_paper_event(event_id) is not None:
            return 0
        if price is not None:
            reason = _price_reason(plan, price.price)
            evidence = {"opening_price": price.price, "price_source": price.source,
                        "price_received_at": price.received_at.isoformat(), "price_sha256": price.sha256}
        else:
            reason, evidence = "OPEN_PRICE_UNAVAILABLE", {}
        db.append_paper_event(event_id, KIND, {**plan, **evidence, "reason": reason,
                              "phase": "OFFICIAL_CLOSE" if official else "OPEN_WINDOW"})
        return 1


def advance_opening_checks(db: SqliteDatabase, store: CaptureStore, now: datetime, config: SystemConfig,
                           *, fetch: Callable[[dict[str, str], date, SystemConfig], dict[str, OpenPrice]] = fetch_fyers_opens) -> int:
    """Run independently of the dashboard and keep late official evidence separate."""
    now = now.astimezone(IST)
    today = now.date()
    count = 0
    latest = latest_completed_session(now)
    days = {today, latest.date()} if latest is not None else {today}
    for day in sorted(days):
        close = daily_session_close(day)
        opens = session_open(day)
        if close is None or now < opens:
            continue
        plans = _due_plans(db, day, now)
        pending = [plan for plan in plans if db.get_paper_event(_event_id(plan["signal_event_id"])) is None]
        if pending and now < opens + OPEN_CHECK_WINDOW:
            membership = store.get(day, "membership")
            series = (parse_report(day, "membership", membership.payload).set_index("Symbol")["Series"].to_dict()
                      if membership is not None and membership.received_at <= now else {})
            names = {plan["ticker"]: f"NSE:{plan['ticker']}-{series.get(plan['ticker'], 'EQ')}" for plan in pending}
            quotes = fetch(names, day, config)
            for plan in pending:
                quote = quotes.get(plan["ticker"])
                if (quote and quote.session == day and opens <= quote.received_at < opens + OPEN_CHECK_WINDOW
                        and math.isfinite(quote.price) and quote.price > 0):
                    count += _save_check(db, plan, quote)
        elif pending:
            for plan in pending:
                count += _save_check(db, plan, None)
        if now >= close and plans:
            official = _official_prices(store, day, now)
            for plan in plans:
                price = official.get(plan["ticker"])
                if price:
                    count += _save_check(db, plan, price, official=True)
    return count


def needs_open_check(row: dict[str, Any]) -> bool:
    return row.get("trade_horizon") == "SWING" and not row.get("is_held")


def opening_key(row: dict[str, Any]) -> tuple[str, str]:
    return symbol_key(str(row.get("ticker", ""))), str(row.get("strategy_id", ""))


def opening_views(db: SqliteDatabase, scan_id: str, now: datetime) -> dict[tuple[str, str], dict[str, Any]]:
    scan = db.get_paper_event(scan_id)
    if scan is None or scan["event_type"] != "SCAN":
        return {}
    views: dict[tuple[str, str], dict[str, Any]] = {}
    for link in scan["payload"].get("signal_links") or []:
        if not isinstance(link, dict) or link.get("selected") is not True or link.get("watchlist") is not False:
            continue
        signal_id = link.get("signal_event_id")
        signal = db.get_paper_event(signal_id) if isinstance(signal_id, str) else None
        if not signal or signal["event_type"] != "SIGNAL":
            continue
        plan = _plan(signal, scan_id)
        if plan is None:
            continue
        opens, expires = map(datetime.fromisoformat, (plan["opens_at"], plan["expires_at"]))
        timely = db.get_paper_event(_event_id(signal["event_id"]))
        official = db.get_paper_event(_event_id(signal["event_id"], True))
        early = timely["payload"] if timely and observed(timely) <= now else {}
        late = official["payload"] if official and observed(official) <= now else {}
        out_of_range = ("OPEN_ABOVE_RANGE", "OPEN_BELOW_RANGE")
        evidence = (late if late.get("reason") in out_of_range and early.get("reason") not in out_of_range else
                    early if early.get("opening_price") is not None else late)
        reason = evidence.get("reason")
        if reason in out_of_range:
            state = "EXPIRED"
        elif now >= expires:
            state, reason = "EXPIRED", "OPEN_WINDOW_ENDED" if early.get("opening_price") is not None else (
                "OFFICIAL_OPEN_AFTER_EXPIRY" if late else "OPEN_PRICE_UNAVAILABLE")
        elif reason == "OPEN_IN_RANGE":
            state = "OPEN_IN_RANGE"
        elif entry_observation(signal, [(scan, link)], opens.date())[1] is not None:
            state, reason = "EXPIRED", "SCAN_NOT_PROSPECTIVE_OR_UNVERIFIED"
        elif now < opens:
            state = "WAITING_FOR_OPEN"
        else:
            state = "AWAITING_OPEN_PRICE"
        views[plan["ticker"], plan["strategy_version"]] = {
            **plan, "state": state, "reason": reason, "opening_price": evidence.get("opening_price"),
            "price_source": evidence.get("price_source"), "price_received_at": evidence.get("price_received_at"),
            "official_opening_price": late.get("opening_price"),
            "official_open_discrepancy": bool(early.get("opening_price") is not None and late
                                              and early["opening_price"] != late.get("opening_price")),
        }
    return views
