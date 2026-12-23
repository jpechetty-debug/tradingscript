"""Validate dated membership and OHLCV for the preregistered swing comparison."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import TransactionCostModel
from .config import IST, SystemConfig
from .coverage_audit import symbol
from .exchange_sessions import calendar_covers, daily_session_close
from .swing_replay import replay_swing

OHLCV = ("Open", "High", "Low", "Close", "Volume")
SOURCE_COLUMNS = ("published_at", "ingested_at", "source")


def trading_sessions(start: str, end: str) -> pd.DatetimeIndex:
    if (not calendar_covers(date.fromisoformat(start)) or not calendar_covers(date.fromisoformat(end))
            or start > end):
        raise ValueError("Holdout dates must be ordered and covered by the bundled NSE calendar")
    return pd.DatetimeIndex([day for day in pd.date_range(start, end) if daily_session_close(day.date()) is not None])


def _read_panel(path: Path, extra: tuple[str, ...], benchmark: str) -> pd.DataFrame:
    rows = pd.read_csv(path, dtype={"session": str, "ticker": str, "source": str})
    required = {"session", "ticker", *SOURCE_COLUMNS, *extra}
    if not required.issubset(rows):
        raise ValueError(f"{path.name} lacks columns {', '.join(sorted(required - set(rows)))}")
    if rows["source"].fillna("").str.strip().eq("").any():
        raise ValueError(f"{path.name} has rows without provenance")
    rows["ticker"] = rows["ticker"].map(lambda ticker: benchmark if symbol(ticker) == benchmark else f"{symbol(ticker)}.NS")
    if not rows["session"].fillna("").str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all():
        raise ValueError(f"{path.name} requires YYYY-MM-DD session dates")
    rows["session"] = pd.to_datetime(rows["session"], format="%Y-%m-%d")
    if rows.duplicated(["session", "ticker"]).any():
        raise ValueError(f"{path.name} must contain one supported vintage per ticker and session")
    for column in ("published_at", "ingested_at"):
        stamps = rows[column].astype("string")
        if not stamps.str.contains(r"(?:Z|[+-][0-9]{2}:[0-9]{2})$", na=False, regex=True).all():
            raise ValueError(f"{path.name} requires timezone-aware {column}")
        rows[column] = pd.to_datetime(stamps, utc=True, format="mixed")
    if (rows["ingested_at"] < rows["published_at"]).any():
        raise ValueError(f"{path.name} has ingestion before publication")
    return rows


@dataclass
class HoldoutInputs:
    history: dict[str, pd.DataFrame]
    members: dict[pd.Timestamp, set[str]]
    coverage: list[dict[str, Any]]
    blockers: list[str]


def validate_inputs(bundle: Path, sessions: pd.DatetimeIndex, *, benchmark: str,
                    expected_members: int, min_prior_bars: int) -> HoldoutInputs:
    membership = _read_panel(bundle / "membership.csv", (), benchmark)
    membership = membership.loc[membership["session"].isin(sessions)]
    if (membership["ticker"] == benchmark).any():
        raise ValueError("Membership must contain tradable stocks only. Supply the benchmark in prices.csv")
    # The November 8 opening was 14:20 IST (NSE/CMTR/76941).
    opens = {day: datetime.combine(day.date(), time(14, 20) if day.date() == date(2026, 11, 8) else time(9, 15), IST)
             for day in sessions}
    membership = membership.loc[membership["ingested_at"] <= pd.to_datetime(membership["session"].map(opens), utc=True)]
    members = {day: set(group["ticker"]) for day, group in membership.groupby("session", sort=True)}
    prices = _read_panel(bundle / "prices.csv", OHLCV, benchmark)
    prices = prices.loc[prices["session"] <= sessions[-1]].copy()
    cutoff = (prices["session"] + pd.Timedelta(hours=23, minutes=59)).dt.tz_localize(IST).dt.tz_convert("UTC")
    dates = {day: daily_session_close(day.date()) for day in pd.DatetimeIndex(prices["session"].unique())
             if calendar_covers(day.date())}
    if dates:
        close = pd.to_datetime(prices["session"].map(dates), utc=True)
        known_2026 = prices["session"].isin(dates)
        prices = prices.loc[~known_2026 | (close.notna() & (prices["published_at"] >= close))]
    cutoff = cutoff.reindex(prices.index)
    minimum_published = prices["session"].dt.tz_localize(IST).dt.tz_convert("UTC")
    prices = prices.loc[(prices["ingested_at"] <= cutoff) & (prices["published_at"] >= minimum_published)].copy()
    columns = list(OHLCV)
    ohlcv = prices[columns].apply(pd.to_numeric, errors="coerce")
    usable = pd.Series(np.isfinite(ohlcv.to_numpy(dtype=float)).all(axis=1), index=ohlcv.index)
    usable &= (ohlcv[columns[:4]] > 0).all(axis=1) & (ohlcv["Volume"] >= 0)
    usable &= ohlcv["High"] >= ohlcv[["Open", "Close", "Low"]].max(axis=1)
    usable &= ohlcv["Low"] <= ohlcv[["Open", "Close", "High"]].min(axis=1)
    prices = prices[["ticker", "session"]].join(ohlcv).loc[usable]
    history = {ticker: frame.set_index("session")[columns].sort_index()
               for ticker, frame in prices.groupby("ticker", sort=True)}
    by_day = {day: set(group["ticker"]) for day, group in prices.groupby("session")}
    benchmark_frame = history.get(benchmark)
    benchmark_dates = benchmark_frame.index if benchmark_frame is not None else pd.DatetimeIndex([])
    prior_benchmark = benchmark_dates[benchmark_dates < sessions[0]]
    carry: set[str] = set()
    coverage: list[dict[str, Any]] = []
    for day in sessions:
        active = members.get(day, set())
        carry.update(active)
        available = by_day.get(day, set())
        prior_dates = benchmark_dates[benchmark_dates < day][-min_prior_bars:] if min_prior_bars else benchmark_dates[:0]
        missing_warmup = sorted(ticker for ticker in active
                                if len(prior_dates) and (ticker not in history or not prior_dates.isin(history[ticker].index).all()))
        coverage.append({
            "session": day.date().isoformat(), "known_members": len(active), "expected_members": expected_members,
            "members_with_price": len(active & available), "benchmark_valid": benchmark in available,
            "missing_members": sorted(active - available), "missing_carry_prices": sorted(carry - active - available),
            "members_missing_prior_bars": missing_warmup,
        })
    blockers: list[str] = []
    if any(row["known_members"] != expected_members for row in coverage):
        blockers.append("Daily membership snapshots are incomplete at the opening decision cutoff.")
    if any(row["missing_members"] or row["missing_carry_prices"] or not row["benchmark_valid"] for row in coverage):
        blockers.append("Dated OHLCV is missing for members, the benchmark, or stocks potentially held after removal.")
    if len(prior_benchmark) < min_prior_bars:
        blockers.append("The benchmark lacks the specified number of valid pre-holdout bars.")
    if any(row["members_missing_prior_bars"] for row in coverage):
        blockers.append("Some members lack OHLCV on the required preceding benchmark sessions.")
    return HoldoutInputs(history, members, coverage, blockers)


def compare(inputs: HoldoutInputs, sessions: pd.DatetimeIndex, plan: dict[str, Any]) -> dict[str, Any]:
    """Compare exactly two fixed arms on the same priced, cash-funded book."""
    if inputs.blockers:
        raise ValueError("Holdout has unresolved membership or price coverage")
    frozen = SystemConfig(**plan["baseline"])
    change = plan["variant"]
    threshold = float(change["value"])
    if (change["field"] != "SWING_BREAKOUT_RVOL" or not frozen.SWING_SETUP_ENABLED or frozen.INTRADAY_ENABLED
            or threshold == frozen.SWING_BREAKOUT_RVOL or not np.isfinite(threshold) or threshold <= 0.0):
        raise ValueError("Expected the active swing rules and a single changed breakout volume threshold")
    variant = replace(frozen, SWING_BREAKOUT_RVOL=threshold)
    costs = TransactionCostModel(**plan["cost_model"])
    histories = {ticker: frame.loc[(frame.index < sessions[0]) | frame.index.isin(sessions)]
                 for ticker, frame in inputs.history.items() if not frame.empty}
    eligible = set().union(*inputs.members.values()) | {frozen.BENCHMARK}
    histories = {ticker: histories[ticker] for ticker in sorted(eligible)}

    def entry_guard(candidate: Any, day: pd.Timestamp) -> str | None:
        return None if f"{symbol(candidate.ticker)}.NS" in inputs.members[day] else "not_a_member_at_entry"

    result: dict[str, Any] = {}
    for name, settings in (("baseline", frozen), ("variant", variant)):
        replay = replay_swing(histories, settings, sessions[0], sessions[-1], costs,
                             members_at_close=inputs.members.__getitem__, entry_guard=entry_guard)
        result[name] = {"net_return": replay.metrics["total_return"], "max_drawdown": replay.metrics["max_drawdown"],
                        "trade_count": len(replay.result.trades), "diagnostics": replay.metrics["diagnostics"]}
    return result
