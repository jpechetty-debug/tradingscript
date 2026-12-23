"""Capture official close reports or audit a dated NSE evidence window."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, time
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import screener_v14_modular as engine  # noqa: E402
from core.application import build_application_runtime  # noqa: E402
from core.config import CONFIG, IST  # noqa: E402
from core.database import SqliteDatabase  # noqa: E402
from core.exchange_sessions import daily_session_close, latest_completed_session  # noqa: E402
from core.market_capture import (  # noqa: E402
    BENCHMARK, KINDS, MEMBER_KEYS, OHLCV, CaptureStore, Observation, capture_missing, parse_report, session_open,
)
from core.opening_checks import advance_opening_checks  # noqa: E402
from core.paper_ledger import paper_policy_id  # noqa: E402
from core.paper_outcomes import advance_paper, next_session  # noqa: E402
from core.paper_reconciliation import reconcile_paper_day, write_daily_report  # noqa: E402
from core.runtime_paths import RuntimePaths  # noqa: E402
from core.services import PersistenceService  # noqa: E402
from core.snapshots import write_json_atomic  # noqa: E402
from core.swing_holdout import trading_sessions  # noqa: E402

FORWARD_WINDOW = ROOT / "docs/market-data-forward-window.json"
PRICE_REPORTS = ("benchmark", "stocks")


def receipt(observation: Observation | None) -> dict[str, Any] | None:
    if observation is None:
        return None
    return {"source": observation.source, "received_at": observation.received_at.isoformat(),
            "source_last_modified": observation.last_modified, "sha256": observation.digest, "timely": observation.timely}


def audit(store: CaptureStore, start: str, end: str, now: datetime) -> tuple[dict[str, Any], list[dict[str, str]]]:
    local = now.astimezone(IST)
    reports = []
    missing: list[dict[str, str]] = []
    for day in trading_sessions(start, end).date:
        membership = store.get(day, "membership")
        benchmark = store.get(day, "benchmark")
        stocks = store.get(day, "stocks")
        close = daily_session_close(day)
        closed = close is not None and close <= local
        member_count, expected, matched = None, None, None
        placeholders: list[str] = []
        if membership is not None:
            members = parse_report(day, "membership", membership.payload)
            member_count = len(members)
            placeholders = members.loc[members["IndexPlaceholder"], "Symbol"].tolist()
            members = members.loc[~members["IndexPlaceholder"]]
            expected = len(members)
            if stocks is not None:
                candles = parse_report(day, "stocks", stocks.payload)
                unmatched = members.merge(candles[list(MEMBER_KEYS)], on=list(MEMBER_KEYS), how="left", indicator=True)
                no_bar = unmatched.loc[unmatched["_merge"] == "left_only", list(MEMBER_KEYS)]
                matched = expected - len(no_bar)
                missing.extend(
                    {"session": day.isoformat(), "ticker": record["Symbol"], "series": record["Series"],
                     "isin": record["ISIN Code"], "reason": "MISSING_OR_INVALID_BAR"}
                    for record in no_bar.to_dict("records")
                )
            elif closed:
                missing.extend(
                    {"session": day.isoformat(), "ticker": record["Symbol"], "series": record["Series"],
                     "isin": record["ISIN Code"], "reason": "NO_STOCK_REPORT"}
                    for record in members.to_dict("records")
                )
        if day > local.date():
            status = "UPCOMING"
        elif day == local.date() and not all((membership, benchmark, stocks)):
            status = "IN_PROGRESS" if local.time() < time(23, 59) else "INCOMPLETE"
        elif not all(observation is not None and observation.timely for observation in (membership, benchmark, stocks)):
            status = "INCOMPLETE"
        else:
            status = "COMPLETE" if matched == expected else "PARTIAL_STOCK_COVERAGE"
        reports.append({
            "session": day.isoformat(), "status": status, "members": member_count, "stock_bars_expected": expected,
            "members_with_bar": matched, "index_placeholders": placeholders,
            "membership": receipt(membership), "benchmark": receipt(benchmark), "stocks": receipt(stocks),
            "membership_status": "OBSERVED_PRE_OPEN" if membership is not None else
            "AWAITING_OPEN" if local < session_open(day) else "MISSING_PRE_OPEN",
        })
    totals = {kind: sum(row[kind] is not None for row in reports) for kind in KINDS}
    timely = {kind: sum(bool(row[kind] and row[kind]["timely"]) for row in reports) for kind in KINDS}
    return ({"start": start, "end": end, "as_of": local.isoformat(), "benchmark": BENCHMARK,
             "expected_sessions": len(reports), "saved_sessions": totals, "timely_sessions": timely,
             "complete_sessions": sum(row["status"] == "COMPLETE" for row in reports), "sessions": reports}, missing)


def publish(store: CaptureStore, out: Path, start: str, end: str, failures: list[str]) -> dict[str, Any]:
    report, missing = audit(store, start, end, datetime.now(IST))
    report["attempt_errors"] = failures
    write_json_atomic(out / "coverage.json", report)
    pd.DataFrame(missing, columns=("session", "ticker", "series", "isin", "reason")).to_csv(
        out / "missing_stock_bars.csv", index=False,
    )
    print(f"{start} to {end} | {report['expected_sessions']} NSE sessions | {report['saved_sessions']} reports saved")
    for failure in failures:
        print(failure, file=sys.stderr)
    return report


def run_due(store: CaptureStore, now: datetime) -> list[str]:
    now = now.astimezone(IST)
    day = now.date()
    close = daily_session_close(day)
    if close is None:
        return []
    if now < session_open(day):
        return capture_missing(store, day, ("membership",))
    if now >= close:
        # Regular index archives are released late in the evening.
        index_ready = time(19) if day.weekday() >= 5 else time(23, 25)
        kinds = PRICE_REPORTS if now.time() >= index_ready else ("stocks",)
        return capture_missing(store, day, kinds)
    return []


def scan_forward_swings(store: CaptureStore, paths: RuntimePaths, now: datetime, *, latest: bool = False) -> str:
    now = now.astimezone(IST)
    completed = latest_completed_session(now)
    if completed is None or (not latest and completed.date() != now.date()):
        return "WAITING_FOR_SESSION_CLOSE"
    day = completed.date()
    entry_day = next_session(day)
    if entry_day is None or now >= session_open(entry_day):
        return "NEXT_OPEN_NOT_AVAILABLE"
    stock_report = store.get(day, "stocks")
    if stock_report is None or not stock_report.timely or stock_report.received_at > now:
        return "WAITING_FOR_OFFICIAL_STOCK_CLOSE"
    persistence = PersistenceService(paths=paths)
    config = replace(CONFIG, SWING_SETUP_ENABLED=True, INTRADAY_ENABLED=False)
    a, b, _ = persistence.load_platt(config)
    policy_id = paper_policy_id(replace(config, PLATT_A=a, PLATT_B=b))
    with persistence.db.get_connection() as conn:
        existing = conn.execute("""
            SELECT 1 FROM paper_events
            WHERE event_type = 'SCAN' AND substr(json_extract(payload, '$.market_date'), 1, 10) = ?
              AND json_extract(payload, '$.paper_policy_id') = ?
            LIMIT 1
        """, (day.isoformat(), policy_id)).fetchone()
    if existing:
        return "ALREADY_RECORDED"
    runtime = build_application_runtime(version=engine.VERSION, persistence=persistence)
    try:
        candidates, picks, regime = engine.run_scan(config=config, services=runtime.services)
    finally:
        runtime.close()
    return "DATA_UNAVAILABLE" if regime is None else f"RECORDED {len(candidates)} candidates and {len(picks)} paper picks"


def export(store: CaptureStore, out: Path, start: str, end: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    days = trading_sessions(start, end).date
    for kind in KINDS:
        columns = list(MEMBER_KEYS if kind != "benchmark" else ("Symbol",))
        if kind == "membership":
            columns.append("IndexPlaceholder")
        else:
            columns.extend(OHLCV)
        columns.extend(("session", "source", "received_at", "source_last_modified", "timely"))
        with (out / f"{kind}.csv").open("w", encoding="utf-8", newline="") as stream:
            pd.DataFrame(columns=columns).to_csv(stream, index=False)
            for day in days:
                observation = store.get(day, kind)
                if observation is None:
                    continue
                data = parse_report(day, kind, observation.payload).assign(
                    session=day.isoformat(), source=observation.source, received_at=observation.received_at.isoformat(),
                    source_last_modified=observation.last_modified, timely=observation.timely,
                )
                data[columns].to_csv(stream, index=False, header=False)


def main() -> None:
    paths = RuntimePaths.discover()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run-due", "paper-scan", "backfill", "audit", "export"))
    parser.add_argument("--store", type=Path, default=paths.state_dir / "market_capture.sqlite3")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--track-paper", action="store_true", help="Advance journal-only paper outcomes with run-due")
    args = parser.parse_args()
    if args.track_paper and args.command != "run-due":
        parser.error("--track-paper requires run-due")
    plan = json.loads(FORWARD_WINDOW.read_text(encoding="utf-8"))
    if bool(args.start) != bool(args.end) or (args.command == "backfill" and not args.start):
        parser.error("Backfill requires both --start and --end")
    start, end = (args.start, args.end) if args.start else (plan["start"], plan["end"])
    days = trading_sessions(start, end).date
    out = args.out or paths.artifacts_dir / "market_data_capture" / f"{start}_{end}"
    now = datetime.now(IST)
    store = CaptureStore(args.store)
    failures: list[str] = []
    if args.command == "run-due":
        failures = run_due(store, now)
        if args.track_paper:
            decision_time = datetime.now(IST)
            db = SqliteDatabase(paths.state_db_file)
            opening_checks = advance_opening_checks(db, store, decision_time, CONFIG)
            totals = advance_paper(db, store, datetime.now(IST))
            scan_status = scan_forward_swings(store, paths, datetime.now(IST))
            report = reconcile_paper_day(paths.state_db_file, decision_time.date())
            write_daily_report(report, paths.artifacts_dir / "paper_reconciliation" / decision_time.date().isoformat())
            print(f"Paper journal | {totals} | Opening checks: {opening_checks}")
            print(f"Forward swing scan | {scan_status}")
    elif args.command == "paper-scan":
        advance_paper(SqliteDatabase(paths.state_db_file), store, now)
        scan_status = scan_forward_swings(store, paths, datetime.now(IST), latest=True)
        report = reconcile_paper_day(paths.state_db_file, datetime.now(IST).date())
        write_daily_report(report, paths.artifacts_dir / "paper_reconciliation" / report["report_date"])
        print(f"Forward swing scan | {scan_status}")
    elif args.command == "backfill":
        completed = [day for day in days if (close := daily_session_close(day)) is not None and close <= now]
        with ThreadPoolExecutor(max_workers=4) as workers:
            for errors in workers.map(partial(capture_missing, store, kinds=PRICE_REPORTS), completed):
                failures.extend(errors)
    elif args.command == "export":
        export(store, out, start, end)
    publish(store, out, start, end, failures)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
