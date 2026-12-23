"""First-observed signals and append-only export of the authoritative paper journal."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterator, TYPE_CHECKING, Sequence
from uuid import uuid4

from .config import SystemConfig
from .database import SqliteDatabase
from .scorer import TickerResult
from .universe import resolve_scan_tickers

if TYPE_CHECKING:
    from .swing_replay import ReplaySignal


_SCAN_SCOPE: ContextVar[dict[str, Any] | None] = ContextVar("paper_scan_scope", default=None)
_RULE_MODULES = ("backtest.py", "config.py", "factors.py", "indicators.py", "live_scan.py", "paper_outcomes.py",
                 "portfolio.py", "regime.py", "scorer.py", "services.py", "swing.py", "universe.py")


@contextmanager
def paper_scan_scope(tickers: list[str] | None, *, regime_override: str | None, no_ema_filter: bool,
                     effective_no_intraday: bool, force_score: bool) -> Iterator[None]:
    token = _SCAN_SCOPE.set({"tickers": tickers, "regime_override": regime_override, "no_ema_filter": no_ema_filter,
                             "no_intraday": effective_no_intraday, "force_score": force_score})
    try:
        yield
    finally:
        _SCAN_SCOPE.reset(token)


@lru_cache(maxsize=1)
def _rule_hashes() -> dict[str, str]:
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in _RULE_MODULES}


def paper_policy_id(config: SystemConfig) -> str:
    scope = dict(_SCAN_SCOPE.get() or {"tickers": None, "regime_override": None, "no_ema_filter": False,
                                     "no_intraday": not config.INTRADAY_ENABLED, "force_score": False})
    scope["tickers"] = sorted(resolve_scan_tickers(scope["tickers"], config.BENCHMARK))
    settings = {key: value for key, value in asdict(config).items()
                if not key.startswith(("FYERS_", "TELEGRAM_", "YFINANCE_", "BACKTEST_"))
                and key not in {"USE_FYERS", "MAX_WORKERS", "settings_payload"}}
    signature = {"rules": _rule_hashes(), "settings": settings, "scope": scope}
    return hashlib.sha256(json.dumps(signature, sort_keys=True, allow_nan=False).encode()).hexdigest()


class PaperLedger:
    def __init__(self, db: SqliteDatabase) -> None:
        self.db = db

    def record_scan(self, market_date: str | None, regime: str, signals: int, selected: int, *,
                    event_id: str | None = None, mode: str = "SWING_RESEARCH",
                    signal_links: list[dict[str, Any]] | None = None, policy_id: str | None = None) -> dict[str, Any]:
        """Record zero-signal days too; repeated scans remain separate observations."""
        payload: dict[str, Any] = {
            "market_date": market_date, "regime": regime, "qualified_signals": signals,
            "selected": selected, "mode": mode, "fill": None,
        }
        if signal_links is not None:
            payload["signal_links"] = signal_links
        if policy_id is not None:
            payload["paper_policy_id"] = policy_id
        return self.db.append_paper_event(event_id or f"scan:{uuid4().hex}", "SCAN", payload)

    def record_engine_scan(self, market_date: str | None, regime: str, results: list[TickerResult],
                           portfolio: list[TickerResult], config: SystemConfig, *,
                           pullbacks: Sequence[Any] = (), event_id: str | None = None) -> dict[str, Any]:
        """Commit one observation and its signal snapshots together, even when there are zero."""
        scan_id = event_id or f"scan:{uuid4().hex}"
        new_results = [result for result in results if not result.is_held]
        selected = {(r.ticker, r.strategy_id) for r in portfolio if not r.is_held}
        with self.db.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            events = self.record_signals(new_results, portfolio, config, scan_event_id=scan_id)
            links = [
                {"signal_event_id": event["event_id"], "selected": (result.ticker, result.strategy_id) in selected,
                 "watchlist": result.is_watchlist}
                for result, event in zip(new_results, events, strict=True)
            ]
            links.extend({"signal_event_id": event["event_id"], "selected": False, "watchlist": False}
                         for event in self.record_pullback_signals(pullbacks, scan_event_id=scan_id))
            return self.record_scan(market_date, regime, len(links), sum(link["selected"] for link in links),
                                    event_id=scan_id, signal_links=links,
                                    mode="SWING_RESEARCH" if config.SWING_SETUP_ENABLED else "ENGINE_PAPER",
                                    policy_id=paper_policy_id(config) if config.SWING_SETUP_ENABLED else None)

    def record_signals(self, results: list[TickerResult], portfolio: list[TickerResult], config: SystemConfig, *,
                       scan_event_id: str | None = None) -> list[dict[str, Any]]:
        selected = {(r.ticker, r.strategy_id) for r in portfolio if not r.is_held}
        parameters = {k: v for k, v in asdict(config).items() if k.startswith("SWING_") or k in {
            "RISK_PER_TRADE_INR", "MAX_PORTFOLIO_RISK_INR", "MAX_CORR", "MAX_SECTOR_PICKS", "CAPITAL_INR",
            "MIN_PROB_WIN", "MIN_EXPECTANCY_R", "COHORT_RANK_WEIGHT", "PORTFOLIO_SIZE",
            "ADV_TURNOVER_FLOOR", "ADV_SHARE_FLOOR", "SLIPPAGE_BPS"}}
        protocol_path = Path(__file__).resolve().parents[1] / "docs" / "swing-hypotheses-v1.json"
        protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest() if protocol_path.exists() else None
        parameters["RESEARCH_PROTOCOL_SHA256"] = protocol_hash
        fingerprint = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
        policy = paper_policy_id(config) if config.SWING_SETUP_ENABLED else None
        events = []
        with self.db.get_connection() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            for result in results:
                swing = result.strategy_id.startswith("SWING_")
                if result.is_held or (not swing and scan_event_id is None):
                    continue
                identity = f"{result.ticker}|{result.strategy_id}|{result.signal_time}|{fingerprint}"
                if swing and policy is not None:
                    identity = f"{identity}|{policy}"
                # A legacy recommendation can change within the same candle.
                if not swing:
                    identity = f"{identity}|{scan_event_id}"
                event_id = "signal:" + hashlib.sha256(identity.encode()).hexdigest()
                existing = self.db.get_paper_event(event_id)
                if existing is not None:
                    events.append(existing)
                    continue
                payload = dict(ticker=result.ticker, strategy_version=result.strategy_id, signal_time=result.signal_time,
                               entry_bound=[result.entry_min, result.entry_max] if swing else None, entry_reference=result.entry,
                               stop=result.stop, target=result.t1, time_stop_bars=result.time_stop_bars,
                               direction=getattr(result, "direction", None),
                               trade_horizon=getattr(result, "trade_horizon", None),
                               shares=result.shares, probability_status=result.probability_status,
                               composite=result.composite, prob_win=result.prob_win,
                               factors=result.factors.as_dict(), factor_weights=result.factors.ic_weights,
                               research_context=getattr(result, "research_context", {}),
                               regime=result.regime, selected=(result.ticker, result.strategy_id) in selected,
                               watchlist=result.is_watchlist,
                               fill=None, exit_reason=None, fees=None, slippage=None,
                               parameters=parameters, parameter_fingerprint=fingerprint)
                if swing:
                    payload["research_protocol"] = {"version": "SWING_STRUCTURAL_V1", "sha256": protocol_hash}
                    if policy is not None:
                        payload["paper_policy_id"] = policy
                else:
                    payload["mode"] = "ENGINE_PAPER"
                if scan_event_id is not None:
                    payload["scan_event_id"] = scan_event_id
                events.append(self.db.append_paper_event(event_id, "SIGNAL", payload))
        return events

    def record_pullback_signals(self, signals: Sequence[Any], *,
                                scan_event_id: str | None = None) -> list[dict[str, Any]]:
        """Idempotent per ticker/strategy/date; entry is next open, so no fill is recorded here."""
        events = []
        for s in signals:
            event_id = "signal:" + hashlib.sha256(f"{s.ticker}|{s.strategy_id}|{s.signal_date}".encode()).hexdigest()
            existing = self.db.get_paper_event(event_id)
            payload = {**asdict(s), "mode": "PAPER_ONLY", "entry": "next_open", "fill": None}
            if scan_event_id is not None:
                payload["scan_event_id"] = scan_event_id
            events.append(existing if existing is not None else self.db.append_paper_event(event_id, "SIGNAL", payload))
        return events

    def record_research_scan(self, results: Sequence[ReplaySignal], market_date: str,
                             parameters: dict[str, Any], provenance: dict[str, Any]) -> list[dict[str, Any]]:
        """Freeze V2 observations with their own protocol, without V1 calibration or selection."""
        fingerprint = hashlib.sha256(json.dumps(parameters, sort_keys=True, allow_nan=False).encode()).hexdigest()
        events = []
        scan_id = f"scan:{uuid4().hex}"
        with self.db.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for result in results:
                identity = f"{result.ticker}|{result.strategy_id}|{result.signal_time}|{fingerprint}"
                event_id = "signal:" + hashlib.sha256(identity.encode()).hexdigest()
                existing = self.db.get_paper_event(event_id)
                if existing is not None:
                    events.append(existing)
                    continue
                payload = dict(ticker=result.ticker, strategy_version=result.strategy_id,
                               signal_time=result.signal_time, entry_reference=result.entry,
                               entry_bound=[result.entry_min, result.entry_max], stop=result.stop,
                               target=result.t1, time_stop_bars=result.time_stop_bars,
                               probability_status="UNAVAILABLE", prob_win=None, expectancy_r=None,
                               composite=result.composite, selected=False, fill=None,
                               research_context=result.research_context, parameters=parameters,
                               parameter_fingerprint=fingerprint, provenance=provenance, scan_event_id=scan_id)
                events.append(self.db.append_paper_event(event_id, "SIGNAL", payload))
            self.db.append_paper_event(scan_id, "SCAN", {
                "market_date": market_date, "mode": "SWING_V2_RESEARCH", "qualified_signals": len(events),
                "selected": 0, "fill": None, "parameters": parameters, "provenance": provenance,
                "signal_links": [{"signal_event_id": event["event_id"], "selected": False, "watchlist": False}
                                 for event in events],
            })
        return events

    def export_jsonl(self, path: Path) -> int:
        """Validate the existing prefix, then append only. Never repair by overwriting."""
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_suffix(path.suffix + ".lock")
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(descriptor)
        try:
            events: list[dict[str, Any]] = []
            cursor = 0
            while batch := self.db.fetch_paper_events(after=cursor):
                events.extend(batch)
                cursor = batch[-1]["sequence"]
            expected = [json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) for event in events]
            previous = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            if previous != expected[:len(previous)]:
                raise ValueError("Export history differs from the paper journal; refusing to rewrite it")
            # A crash-truncated final line must not be concatenated into a new event.
            if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
                raise ValueError("Export has an incomplete final line; refusing to alter history")
            new = expected[len(previous):]
            with path.open("ab") as stream:
                if new:
                    stream.write(("\n".join(new) + "\n").encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            return len(new)
        finally:
            lock.unlink()
