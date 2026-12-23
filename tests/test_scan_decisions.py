"""Exercise explanations alongside the real scan gates and allocator."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core import scorer, services
from core.config import CONFIG, MarketRegimeType
from core.factors import FactorScores
from core.portfolio import optimize_portfolio
from core.regime import MarketRegime
from core.runtime_paths import RuntimePaths
from core.scan_decisions import ScanTrace
from core.services import MarketDataService, PersistenceService, ScanService


def bars(**overrides):
    close = 100. + np.sin(np.arange(60)) * .2
    values = {
        "Open": 99.0, "High": 102.0, "Low": 97.0, "Close": close, "Volume": 1000,
        "EMA_20": 95.0, "EMA_50": 94.0, "EMA_200": 92.0, "Super_Up": True, "ADX": 29.0,
        "ATR": 2.0, "ATR_50_mean": 2.5, "ATR_Pctile": 50.0, "RSI": 60.0, "MACD_Hist": .5,
        "Vol_Avg_20": 1000, "Turnover_Avg_20": 100000, "Up_Day": True, "Dn_Day": False, "RVol_20": 1.0,
    }
    return pd.DataFrame(values | overrides, index=pd.bdate_range("2026-07-01", periods=60))


@pytest.mark.parametrize("panic", [False, True])
def test_scan_reports_actual_gates_missing_symbols_watchlist_and_portfolio(tmp_path, monkeypatch, panic):
    config = replace(CONFIG, SWING_SETUP_ENABLED=False, LEADER_PULLBACK_ENABLED=False, INTRADAY_ENABLED=False,
                     ADV_SHARE_FLOOR=10, ADV_TURNOVER_FLOOR=500, MAX_WORKERS=3, USE_EMA200_FILTER=True,
                     PORTFOLIO_SIZE=1, MIN_PROB_WIN=.6, ENABLE_WATCHLIST=True, WATCHLIST_MIN_PROB=.45)
    prices = {
        config.BENCHMARK: bars(),
        "SHORTDATA.NS": bars().iloc[:15],
        "ILLIQUID.NS": bars(Volume=1, Vol_Avg_20=1, Turnover_Avg_20=100),
        "NOINDICATOR.NS": bars(RSI=float("nan")),
        "TRENDVETO.NS": bars(EMA_200=110),
        "LOWSCORE.NS": bars(),
        "WATCH.NS": bars(),
        "PICK.NS": bars(),
        "ALSO.NS": bars(),
    }
    universe = [ticker for ticker in prices if ticker != config.BENCHMARK] + ["MISSING.NS"]
    regime = MarketRegime(MarketRegimeType.PANIC if panic else MarketRegimeType.TREND_UP, .65, 29., 1., .9, True)
    score_by_symbol = {"LOWSCORE.NS": .3, "WATCH.NS": .5, "PICK.NS": .9, "ALSO.NS": .8}
    monkeypatch.setattr(services, "add_indicators", lambda frame, _: frame)
    monkeypatch.setattr(scorer, "compute_factors", lambda *, ticker, **_: FactorScores(
        .5, .5, .5, .5, .5, .5, .5, score_by_symbol[ticker], {},
        volume_profile=(100., 98., 108.),
    ))
    monkeypatch.setattr(scorer, "composite_to_prob", lambda composite, *_: composite)
    monkeypatch.setattr(scorer, "_compute_sizing_and_expectancy", lambda _, targets, probability, close, *args: (
        1, abs(close - targets.stop), .1, 1., probability,
    ))
    persistence = PersistenceService(paths=RuntimePaths.discover(root=tmp_path))
    service = ScanService(version="test", persistence=persistence,
                          data_service=MarketDataService(fetcher=lambda *_: prices))
    monkeypatch.setattr(service, "_determine_regime", lambda **_: regime)
    output = service.scan(config=config, tickers=universe)
    scan_event = persistence.db.get_paper_event(output.paper_scan_id)
    assert scan_event["payload"]["qualified_signals"] == (0 if panic else 3)
    assert len(scan_event["payload"]["signal_links"]) == (0 if panic else 3)
    report = output.decision_report
    assert report["universe"] == len(universe)
    decisions = {row["ticker"]: row for row in report["symbols"]}
    codes = {ticker: row["code"] for ticker, row in decisions.items()}
    assert codes["MISSING"] == "NO_DAILY_DATA"

    if panic:
        assert all(codes[ticker.removesuffix(".NS")] == "MARKET_REGIME_BLOCKED"
                   for ticker in universe if ticker != "MISSING.NS")
        assert report["stages"]["liquidity"]["checked"] == 0
        assert report["stages"]["regime"]["checked"] == len(universe) - 1
        assert report["stages"]["portfolio"]["checked"] == 0
        return

    assert codes == {
        "MISSING": "NO_DAILY_DATA", "SHORTDATA": "MINIMUM_HISTORY", "ILLIQUID": "TURNOVER_FLOOR",
        "NOINDICATOR": "INDICATOR_UNAVAILABLE", "TRENDVETO": "EMA200_FILTER", "LOWSCORE": "MODEL_SCORE_FLOOR",
        "WATCH": "WATCHLIST_ONLY", "PICK": "RANKED_SELECTION", "ALSO": "PORTFOLIO_CAPACITY",
    }
    assert {stage: (counts["passed"], counts["checked"]) for stage, counts in report["stages"].items()} == {
        "data_quality": (5, 8), "liquidity": (6, 7), "regime": (4, 5), "scoring": (2, 4), "portfolio": (1, 2),
    }
    assert [item.ticker for item in output.portfolio] == ["PICK"]
    assert decisions["WATCH"]["outcome"] == "watchlist"
    assert "Ranked 1 of 2" in decisions["PICK"]["reason"]


def pick(ticker, sector, rank, shares=1, held=False):
    return SimpleNamespace(ticker=ticker, sector=sector, sharpe_rank=rank, shares=shares,
                           entry=100., stop=95., risk_inr=5. * shares, is_held=held)


def test_allocation_traces_cap_correlation_and_existing_position_priority():
    candidates = [pick("HELD", "BANK", 1, held=True), pick("BANK", "BANK", 9),
                  pick("CORRELATED", "IT", 8), pick("NEW", "IT", 6), pick("LATE", "AUTO", 5)]
    correlation = pd.DataFrame([[1., -.9], [-.9, 1.]],
                               index=["HELD.NS", "CORRELATED.NS"], columns=["HELD.NS", "CORRELATED.NS"])
    cfg = replace(CONFIG, PORTFOLIO_SIZE=2, MAX_SECTOR_PICKS=1, MAX_CORR=.7)
    trace = ScanTrace([candidate.ticker for candidate in candidates])
    selected = optimize_portfolio(candidates, cfg, correlation, trace=trace)
    assert selected == optimize_portfolio(candidates, cfg, correlation)
    rows = {row["ticker"]: row for row in trace.report()["symbols"]}
    assert [rows[key]["code"] for key in ("HELD", "BANK", "CORRELATED", "NEW", "LATE")] == [
        "HELD_POSITION_PRIORITY", "SECTOR_LIMIT", "CORRELATION_LIMIT", "RANKED_SELECTION", "PORTFOLIO_CAPACITY",
    ]
    assert "HELD" in rows["CORRELATED"]["reason"] and "0.900" in rows["CORRELATED"]["reason"]


def test_reports_final_portfolio_after_budget_scaling():
    cfg = replace(CONFIG, CAPITAL_INR=150., PORTFOLIO_SIZE=2, MAX_SECTOR_PICKS=1)
    trace = ScanTrace(["SMALL", "LARGE"])
    result = optimize_portfolio([pick("SMALL", "IT", 2), pick("LARGE", "BANK", 1, shares=5)], cfg, trace=trace)
    assert [(candidate.ticker, candidate.shares) for candidate in result] == [("LARGE", 1)]
    rows = {row["ticker"]: row for row in trace.report()["symbols"]}
    assert rows["SMALL"]["code"] == "PORTFOLIO_ZERO_SIZE"
    assert "adjusted the position size" in rows["LARGE"]["reason"]
