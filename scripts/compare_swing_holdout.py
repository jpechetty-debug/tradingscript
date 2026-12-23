"""Audit available swing data and run the frozen comparison only on dated inputs."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CRITERIA = ROOT / "docs/swing-holdout-v1-criteria.json"
sys.path.insert(0, str(ROOT))
from core.coverage_audit import MembershipAudit, audit_coverage, symbol  # noqa: E402
from core.snapshots import write_json_atomic  # noqa: E402
from core.swing_holdout import OHLCV, compare, trading_sessions, validate_inputs  # noqa: E402
from core.universe import ALL_TICKERS  # noqa: E402

REPLAY_MODULES = (
    "alpha_portfolio.py", "backtest.py", "config.py", "exchange_sessions.py", "factors.py",
    "indicators.py", "portfolio.py", "regime.py", "scorer.py", "services.py", "swing.py",
    "swing_exits.py", "swing_holdout.py", "swing_replay.py", "universe.py",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_criteria(path: Path, plan_hash: str) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    criteria = json.loads(raw)
    if not isinstance(criteria, dict) or criteria.get("holdout_plan_sha256") != plan_hash:
        raise ValueError("The acceptance criteria do not match the frozen holdout plan")
    count, limit = criteria.get("minimum_closed_trades_per_arm"), criteria.get("maximum_daily_nav_drawdown")
    if (type(count) is not int or count <= 0
            or not isinstance(limit, (int, float)) or isinstance(limit, bool) or not 0 < limit < 1):
        raise ValueError("Acceptance criteria require a positive trade count and a drawdown fraction between zero and one")
    recorded_at = criteria.get("recorded_at_ist")
    if not isinstance(recorded_at, str):
        raise ValueError("The acceptance criteria require an offset-aware recording time")
    recorded = datetime.fromisoformat(recorded_at)
    if recorded.utcoffset() is None or recorded > datetime.now(recorded.tzinfo):
        raise ValueError("The acceptance criteria require an offset-aware recording time before execution")
    return criteria, hashlib.sha256(raw).hexdigest()


def evaluate_results(runs: dict[str, Any], criteria: dict[str, Any]) -> dict[str, Any]:
    minimum = criteria["minimum_closed_trades_per_arm"]
    limit = criteria["maximum_daily_nav_drawdown"]
    arms = {}
    for name in ("baseline", "variant"):
        stats = runs[name]
        drawdown = stats["max_drawdown"]
        if not math.isfinite(stats["net_return"]) or not math.isfinite(drawdown) or drawdown > 0:
            raise ValueError("Expected finite after-cost return and nonpositive NAV drawdown")
        arms[name] = {"minimum_sample_met": stats["trade_count"] >= minimum,
                      "drawdown_limit_met": -drawdown <= limit}
    baseline, variant = runs["baseline"], runs["variant"]
    if not all(arm["minimum_sample_met"] for arm in arms.values()):
        status = "INCONCLUSIVE_SAMPLE"
    elif not all(arm["drawdown_limit_met"] for arm in arms.values()):
        status = "DRAWDOWN_LIMIT_EXCEEDED"
    elif variant["net_return"] > max(0.0, baseline["net_return"]):
        status = "VARIANT_MET_REVIEW_CRITERIA"
    else:
        status = "VARIANT_DID_NOT_MEET_RETURN_CRITERION"
    return {"status": status, "arms": arms,
            "net_return_change": variant["net_return"] - baseline["net_return"],
            "drawdown_magnitude_change": abs(variant["max_drawdown"]) - abs(baseline["max_drawdown"]),
            "closed_trade_count_change": variant["trade_count"] - baseline["trade_count"]}


def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Expected daily price dates")
    result = frame[list(OHLCV)].copy()
    result.index = (frame.index.tz_convert("Asia/Kolkata").tz_localize(None)
                    if frame.index.tz is not None else frame.index).normalize()
    if not result.index.is_unique or result.index.hasnans:
        raise ValueError("Duplicate or invalid price dates")
    return result.sort_index()


def audit_local_prices(args: argparse.Namespace, benchmark: str, start: str, end: str) -> dict[str, Any]:
    legacy = pd.read_csv(args.legacy_membership)
    members = MembershipAudit(legacy, pd.Timestamp("2022-03-31"))
    symbols = {*ALL_TICKERS, benchmark, *(f"{symbol(t)}.NS" for t in legacy["ticker"])}
    snapshot = pd.read_pickle(args.snapshot)
    older = {ticker: normalize(frame) for ticker, frame in snapshot.items()}
    recovered = dict(older)
    sources: dict[str, str] = {}
    rejected = []
    for ticker in sorted(symbols):
        filename = hashlib.sha256(f"{ticker}|{args.cache_period}|1d".encode()).hexdigest() + ".pkl"
        path = args.cache / filename
        if not path.is_file():
            continue
        try:
            prices = normalize(pd.read_pickle(path))
        except (ValueError, KeyError, OSError, TypeError, AttributeError, EOFError) as exc:
            rejected.append({"ticker": ticker, "reason": str(exc)})
            continue
        sources[ticker] = sha256(path)
        previous = recovered.get(ticker)
        recovered[ticker] = (prices if previous is None else
                             pd.concat([previous, prices.loc[~prices.index.isin(previous.index)]]).sort_index())

    anchor = pd.Timestamp("2026-10-01")
    baseline = audit_coverage(older, pd.DatetimeIndex([anchor]), members, {}, benchmark=benchmark).daily.iloc[0]
    sessions = trading_sessions(start, end)
    audit = audit_coverage(recovered, sessions.union([anchor]), members, {}, benchmark=benchmark)
    audit.daily.to_csv(args.out / "local_price_coverage.csv", index=False)
    write_json_atomic(args.out / "local_price_sources.json", {
        "existing_snapshot_sha256": sha256(args.snapshot), "legacy_membership_sha256": sha256(args.legacy_membership),
        "cache_period": args.cache_period, "local_cache_file_sha256": sources, "rejected_cache_files": rejected,
        "use": "Diagnostic only. Provider cache dates do not establish historical ingestion or revision timing.",
    })
    row = audit.daily.loc[audit.daily["session"] == anchor.date().isoformat()].iloc[0]
    window = audit.daily.loc[audit.daily["session"].between(start, end)]
    return {
        "cache_series_recovered": len(sources), "anchor_session": anchor.date().isoformat(),
        "anchor_declared_members": int(row["declared_members"]),
        "anchor_saved_valid_bars": int(baseline["members_with_valid_bar"]),
        "anchor_recovered_valid_bars": int(row["members_with_valid_bar"]),
        "holdout_min_valid_bars": int(window["members_with_valid_bar"].min()),
        "holdout_max_valid_bars": int(window["members_with_valid_bar"].max()),
        "holdout_benchmark_missing_sessions": window.loc[~window["benchmark_bar_valid"], "session"].tolist(),
        "membership_status": audit.summary["membership_status_sessions"],
        "price_vintage_status": "UNVERIFIED",
    }


def write_summary(report: dict[str, Any], output: Path) -> None:
    period = report["holdout"]
    criteria = report["criteria"]
    evaluation = report["evaluation"]
    lines = [
        "# Frozen swing holdout comparison", "",
        f"**{report['status']}** · {period['start']} to {period['end']} · {report['sessions']} NSE sessions", "",
        f"Baseline breakout relative volume {report['baseline_breakout_rvol']:.2f}×. "
        f"Variant {report['variant']['value']:.2f}×. Both arms use the frozen cost and allocation assumptions.", "",
        "## Preset acceptance criteria", "",
        f"Recorded {criteria['recorded_at_ist']}. Minimum **{criteria['minimum_closed_trades_per_arm']} closed trades per arm**. "
        f"Maximum daily NAV drawdown **{criteria['maximum_daily_nav_drawdown']:.1%} per arm**.", "",
        f"**{evaluation['status']}**", "",
        "| Arm | Net return | Maximum drawdown | Closed trades |", "| --- | ---: | ---: | ---: |",
    ]
    if report["runs"]:
        for name, stats in report["runs"].items():
            lines.append(f"| {name.title()} | {stats['net_return']:.2%} | {abs(stats['max_drawdown']):.2%} | {stats['trade_count']} |")
        lines += ["", f"The variant changed net return by {100 * evaluation['net_return_change']:+.2f} percentage points, "
                  f"drawdown magnitude by {100 * evaluation['drawdown_magnitude_change']:+.2f} percentage points, "
                  f"and closed trades by {evaluation['closed_trade_count_change']:+d}.", "",
                  "| Arm | Sample minimum met | Drawdown limit met |", "| --- | --- | --- |"]
        for name, checks in evaluation["arms"].items():
            sample = "Yes" if checks["minimum_sample_met"] else "No"
            drawdown = "Yes" if checks["drawdown_limit_met"] else "No"
            lines.append(f"| {name.title()} | {sample} | {drawdown} |")
    else:
        lines += ["| Baseline | Unavailable | Unavailable | Unavailable |",
                  "| Variant | Unavailable | Unavailable | Unavailable |", "", "## Unresolved inputs", ""]
        lines += [f"- {reason}" for reason in report["blockers"]]
    diagnostic = report.get("local_price_diagnostic")
    if diagnostic:
        total = diagnostic["anchor_declared_members"]
        lines += ["", "## Local price recovery", "",
                  f"On {diagnostic['anchor_session']}, {diagnostic['anchor_saved_valid_bars']} of {total} legacy-declared "
                  f"members had usable bars in the saved snapshot. The snapshot plus the local cache covers "
                  f"{diagnostic['anchor_recovered_valid_bars']} of {total} against the same denominator.",
                  f"The benchmark is missing from the local cache and saved snapshot on {len(diagnostic['holdout_benchmark_missing_sessions'])} of "
                  f"{report['sessions']} holdout sessions. The legacy membership and cache vintage remain unverified."]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    plan_hash = hashlib.sha256(plan_bytes).hexdigest()
    criteria, criteria_hash = load_criteria(getattr(args, "criteria", DEFAULT_CRITERIA), plan_hash)
    if plan["start"] <= plan["prior_evaluated_through"]:
        raise ValueError("The frozen holdout overlaps its recorded previous evaluation")
    sessions = trading_sessions(plan["start"], plan["end"])
    if len(sessions) < 2:
        raise ValueError("The holdout needs at least two exchange sessions")
    args.out.mkdir(parents=True, exist_ok=True)
    benchmark = plan["baseline"]["BENCHMARK"]
    implementation = {name: hashlib.sha256((ROOT / "core" / name).read_text(encoding="utf-8").encode()).hexdigest()
                      for name in REPLAY_MODULES}
    report: dict[str, Any] = {
        "status": "BLOCKED_INPUTS", "holdout": {key: plan[key] for key in
            ("version", "frozen_on_ist", "start", "end", "universe", "prior_evaluated_through")},
        "sessions": len(sessions), "plan_sha256": plan_hash, "variant": plan["variant"],
        "baseline_breakout_rvol": plan["baseline"]["SWING_BREAKOUT_RVOL"], "cost_model": plan["cost_model"],
        "implementation_sha256": implementation,
        "criteria": criteria, "criteria_sha256": criteria_hash,
        "runs": None, "blockers": [], "evaluation": {"status": "NOT_EVALUATED"},
    }
    if args.snapshot.is_file() and args.legacy_membership.is_file():
        report["local_price_diagnostic"] = audit_local_prices(args, benchmark, plan["start"], plan["end"])
    required = {
        "membership.csv": "No complete dated daily membership panel was supplied for the holdout.",
        "prices.csv": "No dated OHLCV panel with benchmark, warm-up and same-day publication and ingestion evidence was supplied.",
    }
    missing = [reason for name, reason in required.items() if args.bundle is None or not (args.bundle / name).is_file()]
    if plan.get("implementation_sha256") != implementation:
        report["status"] = "BLOCKED_PROTOCOL"
        report["blockers"] = ["The strategy or replay implementation differs from the frozen plan.", *missing]
    elif missing:
        report["blockers"] = missing
    else:
        report["bundle_sha256"] = {name: sha256(args.bundle / name) for name in ("membership.csv", "prices.csv")}
        try:
            inputs = validate_inputs(args.bundle, sessions, benchmark=benchmark, expected_members=plan["expected_members"],
                                     min_prior_bars=plan["min_prior_bars"])
        except (ValueError, TypeError) as error:
            report["blockers"] = [str(error)]
        else:
            pd.DataFrame(inputs.coverage).to_csv(args.out / "holdout_coverage.csv", index=False)
            report["blockers"] = inputs.blockers
            if not inputs.blockers:
                report["runs"] = compare(inputs, sessions, plan)
                report["evaluation"] = evaluate_results(report["runs"], criteria)
                report["status"] = "COMPARED"
    write_json_atomic(args.out / "report.json", report)
    write_summary(report, args.out / "report.md")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "docs/swing-holdout-v1.json")
    parser.add_argument("--criteria", type=Path, default=DEFAULT_CRITERIA,
                        help="Preregistered acceptance thresholds bound to the holdout plan SHA-256")
    parser.add_argument("--bundle", type=Path, help="Directory with trusted membership.csv and prices.csv")
    parser.add_argument("--snapshot", type=Path, default=ROOT / "artifacts/performance_validation/historical.pkl")
    parser.add_argument("--legacy-membership", type=Path, default=ROOT / "artifacts/universe/nifty500_members.csv")
    parser.add_argument("--cache", type=Path, default=ROOT / "state/yfinance")
    parser.add_argument("--cache-period", default="1y")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/swing_holdout/v1")
    args = parser.parse_args()
    report = run(args)
    print(f"{report['status']} | {args.out / 'report.json'}")
    if report["runs"]:
        for name, result in report["runs"].items():
            print(f"{name} | net {result['net_return']:.2%} | drawdown {result['max_drawdown']:.2%} | {result['trade_count']} trades")
        print(report["evaluation"]["status"])
    else:
        for blocker in report["blockers"]:
            print(f"- {blocker}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
