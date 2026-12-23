from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

import core.services as services
from core.config import CONFIG, MarketRegimeType, SecretStr
from core.regime import MarketRegime, RegimeTracker
from core.runtime_paths import RuntimePaths
from core.scorer import TickerResult
from core.services import AlertService, MarketDataService, PersistenceService, ScanService


def _paths(tmp_path) -> RuntimePaths:
    return RuntimePaths.discover(root=tmp_path)


def _scan_df() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=5, freq="B")
    close = pd.Series([100.0, 101.0, 102.5, 103.0, 104.0], index=index)
    return pd.DataFrame(
        {
            "Open": close * 0.99,
            "High": close * 1.01,
            "Low": close * 0.98,
            "Close": close,
            "Volume": [1_000_000] * len(index),
        },
        index=index,
    )


class _FakePersistence:
    def __init__(self, *, platt_a: float = -1.5, platt_b: float = 0.25) -> None:
        self._platt_a = platt_a
        self._platt_b = platt_b

    def create_scan_state(self, config):
        _ = config
        return services.ScanState(platt_a=self._platt_a, platt_b=self._platt_b)


def test_persistence_service_prefers_state_trade_log_over_legacy(tmp_path):
    paths = _paths(tmp_path)
    legacy = tmp_path / "trade_log.json"
    legacy.write_text('[{"source": "legacy"}]', encoding="utf-8")

    state_file = paths.state_dir / "trade_log.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text('[{"source": "state"}]', encoding="utf-8")

    service = PersistenceService(paths)

    assert service.load_trade_log() == [{"source": "state"}]


def test_persistence_service_scopes_relative_artifacts(tmp_path):
    service = PersistenceService(_paths(tmp_path))

    target = service.artifact_path("backtest_results.csv")

    assert target == tmp_path / "artifacts" / "backtest_results.csv"
    assert target.parent.exists()


def test_persistence_service_reads_portfolio_state_from_state_dir(tmp_path):
    paths = _paths(tmp_path)
    portfolio_state = paths.portfolio_state_file
    portfolio_state.parent.mkdir(parents=True, exist_ok=True)
    portfolio_state.write_text(
        '{"current_nav": 875000, "peak_nav": 1000000}',
        encoding="utf-8",
    )

    service = PersistenceService(paths)
    snapshot = service.load_portfolio_state()

    assert snapshot is not None
    assert snapshot.current_nav == pytest.approx(875000)
    assert snapshot.peak_nav == pytest.approx(1000000)


def test_alert_service_filters_by_threshold_and_uses_messenger():
    sent: list[tuple[str, str, str]] = []

    def messenger(message: str, token: str, chat_id: str) -> bool:
        sent.append((message, token, chat_id))
        return True

    service = AlertService(version="test", messenger=messenger)
    config = replace(
        CONFIG,
        TELEGRAM_BOT_TOKEN="token",
        TELEGRAM_CHAT_ID="chat",
        TELEGRAM_ALERT_MIN_PROB=0.6,
        TELEGRAM_ALERT_TOP_N=5,
    )
    regime = MarketRegime(
        regime=MarketRegimeType.TREND_UP,
        breadth=0.7,
        adx_median=25.0,
        atr_ratio=1.0,
        confidence=0.8,
        confirmed=True,
    )
    portfolio = [
        SimpleNamespace(
            ticker="AAA",
            direction="LONG",
            prob_win=0.72,
            expectancy_r=1.1,
            entry=100.0,
            stop=96.0,
            t1=108.0,
            shares=10,
        ),
        SimpleNamespace(
            ticker="BBB",
            direction="LONG",
            prob_win=0.55,
            expectancy_r=0.8,
            entry=50.0,
            stop=48.0,
            t1=54.0,
            shares=20,
        ),
    ]

    service.send_portfolio_summary(portfolio, regime, config)

    assert len(sent) == 1
    message, token, chat_id = sent[0]
    assert "AAA" in message
    assert "BBB" not in message
    assert token == "token"
    assert chat_id == "chat"


def test_alert_service_escapes_html_and_unwraps_secret_str():
    sent: list[tuple[str, str, str]] = []

    def messenger(message: str, token: str, chat_id: str) -> bool:
        sent.append((message, token, chat_id))
        return True

    service = AlertService(version="1.0<beta>", messenger=messenger)
    config = replace(
        CONFIG,
        TELEGRAM_BOT_TOKEN=SecretStr("bot-token-xyz"),
        TELEGRAM_CHAT_ID="chat-123",
        TELEGRAM_ALERT_MIN_PROB=0.6,
        TELEGRAM_ALERT_TOP_N=5,
    )
    regime = MarketRegime(
        regime=MarketRegimeType.TREND_UP,
        breadth=0.7,
        adx_median=25.0,
        atr_ratio=1.0,
        confidence=0.8,
        confirmed=True,
    )
    portfolio = [
        SimpleNamespace(
            ticker="TICKER&CO<TEST>",
            direction="LONG>",
            prob_win=0.75,
            expectancy_r=1.5,
            entry=100.0,
            stop=95.0,
            t1=110.0,
            shares=10,
        ),
    ]

    service.send_portfolio_summary(portfolio, regime, config)

    assert len(sent) == 1
    message, token, chat_id = sent[0]
    assert "1.0&lt;beta&gt;" in message
    assert "TICKER&amp;CO&lt;TEST&gt;" in message
    assert "LONG&gt;" in message
    assert "<TEST>" not in message
    assert token == "bot-token-xyz"
    assert chat_id == "chat-123"


def test_alert_service_uses_injected_alerter():
    captured: dict[str, object] = {}

    class FakeAlerter:
        def send_daily_summary(
            self,
            regime: str,
            top_picks: list[dict[str, object]],
            current_nav: float | None = None,
        ) -> None:
            captured["regime"] = regime
            captured["tickers"] = [pick["ticker"] for pick in top_picks]
            captured["current_nav"] = current_nav

    service = AlertService(version="test", alerter=FakeAlerter())
    config = replace(
        CONFIG,
        TELEGRAM_BOT_TOKEN="token",
        TELEGRAM_CHAT_ID="chat",
        TELEGRAM_ALERT_MIN_PROB=0.6,
    )
    regime = MarketRegime(
        regime=MarketRegimeType.TREND_UP,
        breadth=0.7,
        adx_median=25.0,
        atr_ratio=1.0,
        confidence=0.8,
        confirmed=True,
    )
    portfolio = [
        SimpleNamespace(
            ticker="AAA",
            direction="LONG",
            prob_win=0.72,
            expectancy_r=1.1,
            entry=100.0,
            stop=96.0,
            t1=108.0,
            shares=10,
        )
    ]

    service.send_portfolio_summary(portfolio, regime, config)

    assert captured == {"regime": "TREND_UP", "tickers": ["AAA"], "current_nav": None}


def test_scan_service_scan_uses_injected_fetcher_and_dependencies(monkeypatch):
    raw_data = {
        "AAA.NS": _scan_df(),
        CONFIG.BENCHMARK: _scan_df(),
    }
    fetch_calls: list[tuple[list[str], object]] = []
    score_calls: list[dict[str, object]] = []

    def fetcher(tickers, config):
        fetch_calls.append((list(tickers), config))
        return raw_data

    class FakeGate:
        def __init__(self) -> None:
            self.calls: list[object] = []

        def threshold(self, regime: object) -> float:
            self.calls.append(regime)
            return 0.61

    class FakeScaler:
        def __init__(self) -> None:
            self.calls: list[tuple[float, object]] = []

        def capital_fraction(self, current_nav: float, regime: object) -> float:
            self.calls.append((current_nav, regime))
            return 0.50

    class FakeCalibrator:
        def __init__(self) -> None:
            self.calls = 0

        def current_weights(self) -> dict[str, float]:
            self.calls += 1
            return {"trend": 0.7, "momentum": 0.3}

    regime = MarketRegime(
        regime=MarketRegimeType.TREND_UP,
        breadth=0.68,
        adx_median=29.0,
        atr_ratio=1.1,
        confidence=0.8,
        confirmed=True,
    )
    result = SimpleNamespace(
        ticker="AAA.NS",
        direction="LONG",
        prob_win=0.72,
        expectancy_r=1.2,
        rr_t1=2.4,
        shares=10,
        risk_inr=1_000.0,
    )

    monkeypatch.setattr(services, "add_indicators", lambda df, cfg: df)
    monkeypatch.setattr(services, "compute_sector_rs", lambda processed, bench, cfg: {"LEAD": 1.0})
    monkeypatch.setattr(services, "compute_breadth", lambda processed, cfg: 0.68)
    monkeypatch.setattr(services, "classify_regime", lambda *args, **kwargs: regime)
    monkeypatch.setattr(services, "confidence_position_scale", lambda confidence: 0.8)
    monkeypatch.setattr(services, "passes_static_filters", lambda df, cfg: True)
    monkeypatch.setattr(services, "optimize_portfolio", lambda results, cfg, corr, **_: list(results))

    def fake_score_ticker(**kwargs):
        score_calls.append(kwargs)
        return result

    monkeypatch.setattr(services, "score_ticker", fake_score_ticker)

    config = replace(CONFIG, MAX_WORKERS=1, REGIME_LOCK_MINUTES=0, ICIR_MIN_OBS=99)
    gate = FakeGate()
    scaler = FakeScaler()
    calibrator = FakeCalibrator()
    service = ScanService(
        version="test",
        data_service=MarketDataService(fetcher=fetcher),
        persistence=_FakePersistence(),
        probability_gate=gate,
        capital_scaler=scaler,
        factor_calibrator=calibrator,
        current_nav_provider=lambda: 875_000.0,
    )

    all_results, portfolio, observed_regime = service.scan(config=config, regime_tracker=RegimeTracker())

    assert fetch_calls
    assert score_calls
    assert all_results == [result]
    assert portfolio == [result]
    assert observed_regime == regime
    assert gate.calls == [regime.regime]
    assert scaler.calls == [(875_000.0, regime.regime)]
    assert calibrator.calls == 1
    assert score_calls[0]["config"].MIN_PROB_WIN == 0.61
    assert score_calls[0]["config"].PLATT_A == -1.5
    assert score_calls[0]["config"].PLATT_B == 0.25
    assert score_calls[0]["factor_weights"] == {"trend": 0.7, "momentum": 0.3}
    assert score_calls[0]["capital_fraction"] == pytest.approx(0.4)


def test_scan_service_scan_returns_early_in_panic_regime(monkeypatch):
    raw_data = {
        "AAA.NS": _scan_df(),
        CONFIG.BENCHMARK: _scan_df(),
    }
    scored: list[str] = []
    panic = MarketRegime(
        regime=MarketRegimeType.PANIC,
        breadth=0.12,
        adx_median=35.0,
        atr_ratio=1.4,
        confidence=0.9,
        confirmed=True,
    )

    monkeypatch.setattr(services, "add_indicators", lambda df, cfg: df)
    monkeypatch.setattr(services, "compute_sector_rs", lambda processed, bench, cfg: {"LEAD": 1.0})
    monkeypatch.setattr(services, "compute_breadth", lambda processed, cfg: 0.12)
    monkeypatch.setattr(services, "classify_regime", lambda *args, **kwargs: panic)
    monkeypatch.setattr(services, "score_ticker", lambda **kwargs: scored.append("called"))

    service = ScanService(
        version="test",
        data_service=MarketDataService(fetcher=lambda tickers, cfg: raw_data),
        persistence=_FakePersistence(),
    )
    config = replace(CONFIG, MAX_WORKERS=1, REGIME_LOCK_MINUTES=0)

    all_results, portfolio, observed_regime = service.scan(config=config, regime_tracker=RegimeTracker())

    assert all_results == []
    assert portfolio == []
    assert observed_regime == panic
    assert scored == []


def test_scan_service_honours_cooperative_cancellation_before_fetch():
    from core.services import ScanCancelled

    fetcher = MagicMock()
    service = ScanService(
        version="test",
        data_service=MarketDataService(fetcher=fetcher),
        persistence=_FakePersistence(),
    )

    with pytest.raises(ScanCancelled):
        service.scan(config=CONFIG, cancel_requested=lambda: True)

    fetcher.assert_not_called()


def test_scan_service_backtest_writes_relative_output_under_artifacts(tmp_path, monkeypatch):
    class FakeResults:
        def __init__(self) -> None:
            self.trades = [object()]
            self.overall = SimpleNamespace()
            self.saved_path: str | None = None

        def to_csv(self, path: str) -> None:
            self.saved_path = path

    bench_df = pd.DataFrame({"Close": [100.0]}, index=pd.date_range("2024-01-01", periods=1))
    data_service = MarketDataService(fetcher=lambda tickers, config: {config.BENCHMARK: bench_df})
    persistence = PersistenceService(_paths(tmp_path))
    service = ScanService(version="test", data_service=data_service, persistence=persistence)
    fake_results = FakeResults()

    monkeypatch.setattr("core.services.walk_forward", lambda **kwargs: fake_results)

    result = service.run_backtest(out_csv="walk_forward.csv")

    assert result is fake_results
    assert fake_results.saved_path == str(tmp_path / "artifacts" / "walk_forward.csv")


# ─────────────────────────────────────────────────────────────────────────────
# PersistenceService — save_platt / load_platt round-trip
# ─────────────────────────────────────────────────────────────────────────────

def test_persistence_service_save_and_reload_platt(tmp_path):
    """save_platt writes valid JSON; a fresh service loads it back exactly."""
    service = PersistenceService(_paths(tmp_path))

    service.save_platt(a=-3.14, b=1.57)

    # Reload via a second instance to confirm it's actually persisted to disk
    service2 = PersistenceService(_paths(tmp_path))
    from core.config import CONFIG
    a, b, from_file = service2.load_platt(CONFIG)

    assert from_file is True
    assert a == pytest.approx(-3.14)
    assert b == pytest.approx(1.57)


def test_persistence_service_load_platt_falls_back_to_config_defaults(tmp_path):
    """When no calibration file exists, config defaults are returned."""
    from core.config import CONFIG

    service = PersistenceService(_paths(tmp_path))
    a, b, from_file = service.load_platt(CONFIG)

    assert from_file is False
    assert a == CONFIG.PLATT_A
    assert b == CONFIG.PLATT_B


def test_persistence_service_load_platt_ignores_corrupt_file(tmp_path):
    """A corrupt JSON file falls back to config defaults without raising."""
    from core.config import CONFIG

    paths = _paths(tmp_path)
    paths.platt_calibration_file.parent.mkdir(parents=True, exist_ok=True)
    paths.platt_calibration_file.write_text("not valid json", encoding="utf-8")

    service = PersistenceService(paths)
    a, b, from_file = service.load_platt(CONFIG)

    assert from_file is False
    assert a == CONFIG.PLATT_A


def test_persistence_service_save_portfolio_state_round_trip(tmp_path):
    """save_portfolio_state writes valid JSON; load returns the same values."""
    service = PersistenceService(_paths(tmp_path))

    service.save_portfolio_state(current_nav=923_000.0, peak_nav=1_050_000.0)

    snapshot = service.load_portfolio_state()
    assert snapshot is not None
    assert snapshot.current_nav == pytest.approx(923_000.0)
    assert snapshot.peak_nav == pytest.approx(1_050_000.0)


def test_persistence_service_load_portfolio_state_returns_none_when_missing(tmp_path):
    service = PersistenceService(_paths(tmp_path))
    assert service.load_portfolio_state() is None


# ─────────────────────────────────────────────────────────────────────────────
# MarketDataService — error paths
# ─────────────────────────────────────────────────────────────────────────────

def test_market_data_service_raises_on_empty_fetch():
    """prepare_scan_data must raise ValueError when the fetcher returns nothing."""
    service = MarketDataService(fetcher=lambda tickers, cfg: {})
    from core.config import CONFIG
    import pytest
    with pytest.raises(ValueError, match="No data fetched"):
        service.prepare_scan_data(["SBIN.NS"], CONFIG)


def test_market_data_service_raises_when_benchmark_missing():
    """prepare_scan_data must raise ValueError when the benchmark ticker is absent."""
    from core.config import CONFIG
    import pandas as pd

    index = pd.date_range("2024-01-01", periods=5, freq="B")
    close = pd.Series([100.0] * 5, index=index)
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": [1_000_000] * 5})

    # Return data for a non-benchmark ticker only
    def fetcher(tickers, cfg):
        return {"NOT_THE_BENCHMARK.NS": df}

    service = MarketDataService(fetcher=fetcher)
    with pytest.raises(ValueError, match="Benchmark"):
        service.prepare_scan_data(["NOT_THE_BENCHMARK.NS"], CONFIG)


def test_market_data_service_default_fetcher():
    """MarketDataService should use fetch_daily_batch by default."""
    from core.data_provider import fetch_daily_batch
    service = MarketDataService()
    assert service._fetcher is fetch_daily_batch


# ─────────────────────────────────────────────────────────────────────────────
# ScanService.run_calibration — full path and edge cases
# ─────────────────────────────────────────────────────────────────────────────

def _make_trade_log(tmp_path, records: list[dict]) -> "PersistenceService":
    """Write a trade_log.json and return a PersistenceService pointing at it."""
    paths = _paths(tmp_path)
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    paths.trade_log_file.write_text(json.dumps(records), encoding="utf-8")
    return PersistenceService(paths)


def test_run_calibration_fits_platt_from_trade_log(tmp_path):
    """Given a valid trade log with enough samples, Platt A/B should be saved."""
    records = [
        {"composite": float(i) * 0.1, "pnl": 1.0 if i % 2 == 0 else -1.0, "factors": {}}
        for i in range(1, 41)
    ]
    persistence = _make_trade_log(tmp_path, records)

    service = ScanService(version="test", persistence=persistence)
    service.run_calibration(calib_offset=5)

    # Platt file should now exist in the state dir
    assert persistence.paths.platt_calibration_file.exists()
    payload = json.loads(persistence.paths.platt_calibration_file.read_text())
    assert "A" in payload and "B" in payload


def test_run_calibration_skips_when_trade_log_empty(tmp_path, caplog):
    """An empty trade log should log a warning and not write a calibration file."""
    persistence = _make_trade_log(tmp_path, [])

    service = ScanService(version="test", persistence=persistence)
    with caplog.at_level("WARNING", logger="sovereign.services"):
        service.run_calibration()

    assert not persistence.paths.platt_calibration_file.exists()


def test_run_calibration_skips_when_too_few_samples(tmp_path, caplog):
    """Fewer than 5 samples must not attempt fitting (avoid degenerate Platt)."""
    records = [{"composite": 0.5, "pnl": 1.0}, {"composite": 0.4, "pnl": -1.0}]
    persistence = _make_trade_log(tmp_path, records)

    service = ScanService(version="test", persistence=persistence)
    with caplog.at_level("WARNING", logger="sovereign.services"):
        service.run_calibration()

    assert not persistence.paths.platt_calibration_file.exists()
    assert "Insufficient" in caplog.text


def test_run_calibration_uses_factor_composite_when_missing(tmp_path):
    """When 'composite' key is absent, the dot-product of factors is used."""
    from core.factors import DEFAULT_WEIGHTS

    records = [
        {
            "factors": {k: float(i) * 0.05 for k in DEFAULT_WEIGHTS},
            "pnl": 1.0 if i % 2 == 0 else -1.0,
        }
        for i in range(1, 31)
    ]
    persistence = _make_trade_log(tmp_path, records)

    service = ScanService(version="test", persistence=persistence)
    service.run_calibration(calib_offset=5)  # must not raise

    assert persistence.paths.platt_calibration_file.exists()


# ─────────────────────────────────────────────────────────────────────────────
# RuntimeComponents — context manager and stop()
# ─────────────────────────────────────────────────────────────────────────────

def test_runtime_components_context_manager_stops_calibrator():
    """Using RuntimeComponents as a context manager must stop the calibrator thread."""
    from core.runtime_components import create_runtime_components

    with create_runtime_components() as components:
        assert components.calibrator._running is True

    assert components.calibrator._running is False


def test_runtime_components_stop_is_idempotent():
    """Calling stop() twice must not raise."""
    from core.runtime_components import create_runtime_components

    components = create_runtime_components()
    components.stop()
    components.stop()  # must not raise


# ─────────────────────────────────────────────────────────────────────────────
# Production Path Unmocked Integration Tests (ThreadPoolExecutor & Hysteresis)
# ─────────────────────────────────────────────────────────────────────────────

def test_score_candidates_production_path_unmocked_threads_open_position(tmp_path):
    """
    Verify the real ThreadPoolExecutor loop in _score_candidates() (unmocked score_ticker):
    1. Runs score_candidate_pass1 with is_open_position=True and held_direction for held positions.
    2. Runs apply_cohort_factor_ranking.
    3. Runs score_candidate_pass2 with is_open_position=True, allowing a held candidate
       with prob_win in [PROB_HOLD_FLOOR, MIN_PROB_WIN) to pass with is_held=True,
       while an identical new candidate is rejected.
    """
    assert services.score_ticker is services._DEFAULT_SCORE_TICKER

    n = 120
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    base_df = pd.DataFrame(
        {
            "Open": np.linspace(100, 110, n),
            "High": np.linspace(101, 112, n),
            "Low": np.linspace(99, 109, n),
            "Close": np.linspace(100, 110, n),
            "Volume": np.full(n, 1_000_000.0),
        },
        index=dates,
    )

    config = replace(
        CONFIG,
        MAX_WORKERS=2,
        MIN_EXPECTANCY_R=0.0,
        PLATT_A=1.0,
        PLATT_B=-0.55,
        MIN_PROB_WIN=0.52,
        PROB_HOLD_FLOOR=0.47,
        REGIME_LOCK_MINUTES=0,
        ENABLE_WATCHLIST=False,
    )

    raw_data = {
        "HELD.NS": base_df.copy(),
        "NEW.NS": base_df.copy(),
        config.BENCHMARK: base_df.copy(),
    }
    data_svc = MarketDataService(fetcher=lambda tickers, cfg: raw_data)
    prepared = data_svc.prepare_scan_data(list(raw_data.keys()), config)

    paths = _paths(tmp_path)
    persistence = PersistenceService(paths)
    persistence.save_open_positions([
        {
            "ticker": "HELD.NS",
            "direction": "LONG",
            "entry": 105.0,
            "shares": 10,
            "stop": 90.0,
            "t1": 130.0,
            "prob_win": 0.49,
            "composite": 0.63,
        }
    ])

    state = persistence.create_scan_state(config)
    assert "HELD.NS" in state.open_positions
    assert "NEW.NS" not in state.open_positions

    regime = MarketRegime(
        regime=MarketRegimeType.TREND_UP,
        breadth=0.8,
        adx_median=25.0,
        atr_ratio=1.0,
        confidence=0.8,
        confirmed=True,
    )

    service = ScanService(version="test", persistence=persistence, data_service=data_svc)

    all_results, elapsed = service._score_candidates(
        prepared=prepared,
        regime=regime,
        config=config,
        state=state,
        session="OPENING_RANGE",
        debug=True,
        force_score=False,
    )

    # Production ThreadPoolExecutor loop must run and return results
    assert elapsed >= 0.0
    assert len(all_results) == 1
    held_res = all_results[0]
    assert held_res.ticker == "HELD"
    assert held_res.is_held is True
    assert "HeldPos" in held_res.reasons
    assert 0.47 <= held_res.prob_win < 0.52


def test_scan_service_scan_production_path_end_to_end_unmocked(tmp_path):
    """
    End-to-end integration test of ScanService.scan() on the production path:
    Exercises data preparation, stop monitoring, regime confirmation, unmocked ThreadPoolExecutor scoring,
    portfolio optimization, and SQLite open_positions synchronization.
    """
    assert services.score_ticker is services._DEFAULT_SCORE_TICKER

    n = 120
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    base_df = pd.DataFrame(
        {
            "Open": np.linspace(100, 110, n),
            "High": np.linspace(101, 112, n),
            "Low": np.linspace(99, 109, n),
            "Close": np.linspace(100, 110, n),
            "Volume": np.full(n, 1_000_000.0),
        },
        index=dates,
    )

    config = replace(
        CONFIG,
        MAX_WORKERS=2,
        MIN_EXPECTANCY_R=0.0,
        PLATT_A=1.0,
        PLATT_B=-0.55,
        MIN_PROB_WIN=0.52,
        PROB_HOLD_FLOOR=0.47,
        REGIME_LOCK_MINUTES=0,
        ENABLE_WATCHLIST=False,
    )

    raw_data = {
        "HELD.NS": base_df.copy(),
        "NEW.NS": base_df.copy(),
        "STOPPED.NS": base_df.copy(),
        config.BENCHMARK: base_df.copy(),
    }

    tracker = RegimeTracker()
    tracker.push(MarketRegimeType.TREND_UP, 1.0)
    tracker.push(MarketRegimeType.TREND_UP, 1.0)

    paths = _paths(tmp_path)
    persistence = PersistenceService(paths)
    persistence.save_open_positions([
        {
            "ticker": "HELD.NS",
            "direction": "LONG",
            "entry": 105.0,
            "shares": 10,
            "stop": 90.0,
            "t1": 130.0,
            "prob_win": 0.49,
            "composite": 0.63,
        },
        {
            "ticker": "STOPPED.NS",
            "direction": "LONG",
            "entry": 105.0,
            "shares": 10,
            "stop": 115.0,  # Current candle Low=109.0 <= stop=115.0 -> Breached!
            "opened_at": "2024-01-01T10:00:00+05:30",
            "t1": 130.0,
            "prob_win": 0.49,
            "composite": 0.63,
        },
    ])

    data_service = MarketDataService(fetcher=lambda tickers, cfg: raw_data)
    service = ScanService(version="test", data_service=data_service, persistence=persistence)

    output = service.scan(config=config, regime_tracker=tracker)

    # 1. Stop monitoring correctly eliminated STOPPED.NS before scoring
    assert all(r.ticker != "STOPPED" for r in output.candidates)

    # 2. Candidate outputs: only HELD qualified (NEW rejected by MIN_PROB_WIN=0.52)
    assert len(output.candidates) == 1
    assert output.candidates[0].ticker == "HELD"
    assert output.candidates[0].is_held is True
    assert "HeldPos" in output.candidates[0].reasons
    assert output.candidates[0].entry == 105.0
    assert output.candidates[0].stop == 90.0
    assert output.candidates[0].shares == 10

    # 3. Portfolio selection: HELD seated
    assert len(output.portfolio) == 1
    assert output.portfolio[0].ticker == "HELD"

    # 4. Open positions persistence synchronization: HELD kept, STOPPED removed
    persisted = persistence.load_open_positions()
    assert "HELD" in persisted or "HELD.NS" in persisted
    assert "STOPPED" not in persisted and "STOPPED.NS" not in persisted


def test_score_candidates_legacy_mock_held_direction_and_min_bars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    records_received: list[dict[str, Any]] = []

    def mock_custom_score_ticker(**kwargs: Any) -> Optional[TickerResult]:
        records_received.append(kwargs)
        ticker = kwargs.get("ticker", "")
        if "SHORTPOS" in ticker:
            res = MagicMock(spec=TickerResult)
            res.ticker = "SHORTPOS"
            res.sector = "IT"
            res.direction = "SHORT"
            res.prob_win = 0.55
            res.is_watchlist = False
            res.is_held = True
            res.reasons = ["HeldPos"]
            res.shares = 10
            res.risk_inr = 1000.0
            res.entry = 500.0
            res.stop = 515.0
            res.t1 = 470.0
            res.expectancy_r = 1.0
            res.rr_t1 = 2.0
            res.trade_horizon = "SWING"
            return res
        return None

    # Monkeypatch services.score_ticker to trigger _score_candidates_legacy_mock
    monkeypatch.setattr(services, "score_ticker", mock_custom_score_ticker)

    paths = _paths(tmp_path)
    persistence = PersistenceService(paths)
    persistence.save_open_positions([
        {
            "ticker": "SHORTPOS.NS",
            "direction": "SHORT",
            "entry": 500.0,
            "shares": 10,
            "stop": 515.0,
            "t1": 470.0,
            "prob_win": 0.55,
            "composite": 0.65,
        }
    ])

    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    c = pd.Series([500.0] * 60, index=dates)
    df_valid = pd.DataFrame({"Open": c, "High": c + 2, "Low": c - 2, "Close": c, "Volume": 500_000})

    # Short dataframe with only 20 bars (< 50 min_bars)
    dates_short = pd.date_range("2024-01-01", periods=20, freq="B")
    c_short = pd.Series([100.0] * 20, index=dates_short)
    df_short_bars = pd.DataFrame({"Open": c_short, "High": c_short + 1, "Low": c_short - 1, "Close": c_short, "Volume": 500_000})

    raw_data = {
        CONFIG.BENCHMARK: df_valid,
        "SHORTPOS.NS": df_valid,
        "UNDERSIZED.NS": df_short_bars,
    }

    data_service = MarketDataService(fetcher=lambda tickers, cfg: raw_data)
    service = ScanService(version="test", data_service=data_service, persistence=persistence)

    tracker = RegimeTracker()
    _ = service.scan(config=replace(CONFIG, MAX_WORKERS=1), regime_tracker=tracker)

    # 1. Verify that UNDERSIZED.NS was filtered out by min_bars=50
    assert not any("UNDERSIZED" in r.get("ticker", "") for r in records_received)

    # 2. Verify that SHORTPOS received held_direction="SHORT" and is_open_position=True
    short_calls = [r for r in records_received if "SHORTPOS" in r.get("ticker", "")]
    assert len(short_calls) == 1
    assert short_calls[0]["held_direction"] == "SHORT"
    assert short_calls[0]["is_open_position"] is True
