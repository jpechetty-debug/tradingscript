"""Require a completed, current NSE daily series for live recommendations."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Any

import pandas as pd

from .config import IST, SystemConfig
from .data_provider import MarketDataConfig, fetch_daily_batch
from .exchange_sessions import latest_completed_session
from .paper_ledger import PaperLedger
from .regime import compute_sector_rs
from .scan_decisions import ScanTrace, exclude
from .scan_quality import ScanDataEvidence, collect_data_evidence, current_daily_history, has_current_daily_candle, scan_data_quality
from .services import MarketDataService, PreparedScanData, ScanMetrics, ScanOutput, ServiceBundle, _rank_sectors
from .services import configure_services as configure_base_services


class LiveDataUnavailable(RuntimeError):
    def __init__(self, evidence: ScanDataEvidence, exclusions: dict[str, tuple[str, str]], reason: str) -> None:
        super().__init__(reason)
        self.evidence = evidence
        self.exclusions = exclusions


class _ValidatedInput(MarketDataService):
    """Feed the verified histories through the existing indicator pipeline."""

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self.frames = frames

    def fetch_universe(self, tickers: list[str], config: SystemConfig,
                       metrics: ScanMetrics | None = None) -> dict[str, pd.DataFrame]:
        return self.frames


def fetch_live_daily(tickers: list[str], config: MarketDataConfig) -> dict[str, pd.DataFrame]:
    now = datetime.now(IST)
    expected = latest_completed_session(now)
    if expected is None:
        return {}
    return fetch_daily_batch(tickers, config, accept_candle=lambda frame: has_current_daily_candle(frame, expected, now))


class LiveMarketDataService(MarketDataService):
    def __init__(self, fetcher=fetch_live_daily) -> None:
        super().__init__(fetcher=fetcher)

    def prepare_scan_data(self, tickers: list[str], config: SystemConfig, metrics: ScanMetrics | None = None,
                          *, restrict_to_requested: bool = False) -> PreparedScanData:
        raw = self.fetch_universe(tickers, config, metrics)
        now = datetime.now(IST)
        expected = latest_completed_session(now)
        benchmark = config.BENCHMARK
        verified: dict[str, pd.DataFrame] = {}
        exclusions: dict[str, tuple[str, str]] = {}
        for ticker in dict.fromkeys([benchmark, *tickers]):
            if expected is None:
                exclusions[ticker] = ("EXCHANGE_SESSION_UNKNOWN", "The NSE calendar cannot verify the latest completed session.")
            elif ticker not in raw:
                exclusions[ticker] = ("NO_DAILY_DATA", "No daily candles were returned for this symbol.")
            else:
                history = current_daily_history(raw[ticker], expected, now)
                if history is None:
                    exclusions[ticker] = ("DAILY_CANDLE_NOT_CURRENT", f"A valid completed daily candle is required for {expected.date()}.")
                else:
                    verified[ticker] = history

        if benchmark not in verified:
            raise LiveDataUnavailable(collect_data_evidence(tickers, benchmark, raw, {}, now), exclusions,
                                      exclusions[benchmark][1])
        try:
            prepared = _ValidatedInput(verified).prepare_scan_data(tickers, config, metrics,
                                                                 restrict_to_requested=restrict_to_requested)
        except ValueError as exc:
            raise LiveDataUnavailable(collect_data_evidence(tickers, benchmark, raw, {}, now), exclusions, str(exc)) from exc

        evidence = collect_data_evidence(tickers, benchmark, raw, prepared.processed, now)
        quality, candles = scan_data_quality(evidence, now)
        if quality["benchmark"]["status"] != "CURRENT":
            raise LiveDataUnavailable(evidence, exclusions, "The current benchmark candle could not be processed.")
        processed = {ticker: frame for ticker, frame in prepared.processed.items()
                     if candles[ticker.removesuffix(".NS")]["status"] == "CURRENT"}
        exclusions.update(prepared.data_exclusions)
        if len(processed) == 1:
            raise LiveDataUnavailable(evidence, exclusions, "No requested stock has a usable candle for the latest completed NSE session.")
        sectors = prepared.sector_rs if len(processed) == len(prepared.processed) else compute_sector_rs(
            processed, prepared.bench_series, config,
        )
        return replace(prepared, raw_data={ticker: verified[ticker] for ticker in processed}, processed=processed,
                       sector_rs=sectors, sector_ranks=_rank_sectors(sectors), data_evidence=evidence, data_exclusions=exclusions)


def configure_live_services(*, data_service: MarketDataService | None = None, **kwargs: Any) -> ServiceBundle:
    return configure_base_services(data_service=data_service if data_service is not None else LiveMarketDataService(), **kwargs)


def unavailable_scan(error: LiveDataUnavailable, bundle: ServiceBundle, config: SystemConfig) -> ScanOutput:
    benchmark = error.evidence["benchmark"]
    trace = ScanTrace([ticker for ticker in error.evidence["candles"] if ticker != benchmark])
    for ticker in trace.symbols:
        code, reason = error.exclusions.get(f"{ticker}.NS", ("MARKET_DATA_UNAVAILABLE", str(error)))
        exclude(trace.for_symbol(ticker), "data_quality", code, reason)
    mode = "SWING_RESEARCH" if config.SWING_SETUP_ENABLED else "ENGINE_PAPER"
    event = PaperLedger(bundle.persistence.db).record_scan(None, "DATA_UNAVAILABLE", 0, 0, mode=mode, signal_links=[])
    return ScanOutput([], [], None, data_evidence=error.evidence, decision_report=trace.report(), paper_scan_id=event["event_id"])
