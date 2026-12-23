"""
screener_v14_modular.py
=======================
Backward-compatible library entry point for the Sovereign Engine.

All runtime orchestration lives in ``core/``:

- ``core/services.py``       — :class:`ScanService`, :class:`AlertService`,
                               :class:`PersistenceService`, :class:`ServiceBundle`,
                               :func:`configure_services`
- ``core/runtime_paths.py``  — state / artifacts / logs directory layout
- ``core/backtest.py``       — walk-forward engine + :class:`TransactionCostModel`

This module re-exports the most-used symbols and provides thin CLI-facing
wrappers (``run_scan``, ``run_backtest``, ``run_calibration``) so that
``run.py`` and external tooling that did ``from screener_v14_modular import …``
continue to work without modification.

* Module-level ``ensure_runtime_dirs()`` / ``setup_logging()`` side-effects —
  these ran on every import, including in tests.  They are now called once
  inside ``main()``.
* Module-level ``_DEFAULT_SERVICES`` lazy singleton — constructed on first
  access via ``__getattr__``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from core.backtest import WalkForwardResult
from core.config import CONFIG, SystemConfig
from core.live_scan import LiveDataUnavailable, unavailable_scan
from core.live_scan import configure_live_services as configure_services
from core.opening_checks import opening_views
from core.paper_ledger import paper_scan_scope
from core.paper_reconciliation import current_forward_paper_evidence, paper_release_for
from core.regime import MarketRegime, RegimeTracker
from core.runtime_paths import RUNTIME_PATHS, ensure_runtime_dirs
from core.scan_decisions import symbol_key
from core.scorer import TickerResult
from core.services import ScanCancelled, ServiceBundle
from core.telemetry import setup_logging

try:
    from importlib.metadata import PackageNotFoundError, version as _pkg_version
    VERSION: str = _pkg_version("sovereign-engine")
except (PackageNotFoundError, ImportError):
    VERSION = "14.6.0"  # fallback when package is not pip-installed

log = logging.getLogger("sovereign")

# ---------------------------------------------------------------------------
# Lazy default service bundle — constructed on first access, not at import.
# ---------------------------------------------------------------------------

_DEFAULT_SERVICES: Optional[ServiceBundle] = None


def _get_default_services() -> ServiceBundle:
    global _DEFAULT_SERVICES
    if _DEFAULT_SERVICES is None:
        _DEFAULT_SERVICES = configure_services(version=VERSION)
    return _DEFAULT_SERVICES


def __getattr__(name: str) -> Any:
    if name == "PERSISTENCE":
        return _get_default_services().persistence
    if name == "SCAN_SERVICE":
        return _get_default_services().scan_service
    if name == "ALERT_SERVICE":
        return _get_default_services().alert_service
    raise AttributeError(name)


def _resolve_services(services: Optional[ServiceBundle]) -> ServiceBundle:
    return services if services is not None else _get_default_services()


# ---------------------------------------------------------------------------
# Public compatibility wrappers
# ---------------------------------------------------------------------------

def run_scan(
    config: SystemConfig = CONFIG,
    debug: bool = False,
    no_intraday: bool = False,
    regime_tracker: Optional[RegimeTracker] = None,
    regime_override: Optional[str] = None,
    no_ema_filter: bool = False,
    force_score: bool = False,
    services: Optional[ServiceBundle] = None,
    cancel_requested: Optional[Callable[[], bool]] = None,
    tickers: list[str] | None = None,
) -> tuple[list[TickerResult], list[TickerResult], Optional[MarketRegime]]:
    """
    Compatibility wrapper over :meth:`ScanService.scan`.

    ``no_intraday`` suppresses all MIS/intraday candidates.
    ``tickers=None`` retains the default universe; explicit lists restrict candidates.
    """
    bundle = _resolve_services(services)
    try:
        with paper_scan_scope(tickers, regime_override=regime_override, no_ema_filter=no_ema_filter,
                              effective_no_intraday=no_intraday or not config.INTRADAY_ENABLED, force_score=force_score):
            return bundle.scan_service.scan(
                config=config,
                debug=debug,
                regime_tracker=regime_tracker,
                regime_override=regime_override,
                no_ema_filter=no_ema_filter,
                no_intraday=no_intraday,
                force_score=force_score,
                cancel_requested=cancel_requested,
                tickers=tickers,
            )
    except LiveDataUnavailable as exc:
        if cancel_requested is not None and cancel_requested():
            raise ScanCancelled("Scan cancelled before recording unavailable data") from exc
        log.warning("Live recommendations unavailable: %s", exc)
        return unavailable_scan(exc, bundle, config)


def get_last_sector_rs(services: Optional[ServiceBundle] = None) -> dict[str, float]:
    """Return the last computed sector relative strength dictionary."""
    bundle = _resolve_services(services)
    return bundle.scan_service.get_last_sector_rs()


def _send_alert(
    portfolio: list[TickerResult],
    regime: MarketRegime,
    config: SystemConfig,
    services: Optional[ServiceBundle] = None,
    *,
    paper_scan_id: str | None = None,
) -> None:
    bundle = _resolve_services(services)
    swing = [row for row in portfolio if row.trade_horizon == "SWING" and not row.is_held]
    if swing:
        eligible = set()
        if paper_scan_id:
            now = datetime.now(timezone.utc)
            db = bundle.persistence.db
            checks = opening_views(db, paper_scan_id, now)
            evidence = current_forward_paper_evidence(db.db_path, now)
            eligible = {key for key, check in checks.items() if check["state"] == "OPEN_IN_RANGE"
                        and paper_release_for(evidence, check)["state"] == "PAPER_EVIDENCE_MET"}
        portfolio = [row for row in portfolio if row.trade_horizon != "SWING" or row.is_held
                     or (symbol_key(row.ticker), row.strategy_id) in eligible]
    if portfolio:
        bundle.alert_service.send_portfolio_summary(portfolio, regime, config)


def run_calibration(*, services: Optional[ServiceBundle] = None) -> None:
    bundle = _resolve_services(services)
    log.info("Starting Platt calibration from %s…", bundle.persistence.paths.trade_log_file)
    bundle.scan_service.run_calibration()


def run_backtest(
    config: SystemConfig = CONFIG,
    train_days: int = 120,
    test_days: int = 20,
    step_days: int = 20,
    out_csv: str = "backtest_results.csv",
    direction: str = "LONG",
    debug: bool = False,
    services: Optional[ServiceBundle] = None,
    horizon_filter: str = "SWING",
) -> WalkForwardResult:
    bundle = _resolve_services(services)
    log.info(
        "Starting walk-forward backtest | train=%d test=%d step=%d direction=%s horizon=%s",
        train_days, test_days, step_days, direction, horizon_filter,
    )

    results = bundle.scan_service.run_backtest(
        config=config,
        train_days=train_days,
        test_days=test_days,
        step_days=step_days,
        out_csv=out_csv,
        direction=direction,
        debug=debug,
        horizon_filter=horizon_filter,
    )

    overall = results.overall
    if overall is None:
        return results

    # Compute gross total R for comparison (costs were deducted per-trade)
    gross_total = sum(t.gross_r_multiple for t in results.trades) if results.trades else 0.0
    total_friction = sum(t.friction_r_applied for t in results.trades) if results.trades else 0.0

    print("\n" + "=" * 64)
    print(f"  Walk-Forward Backtest Summary  (v{VERSION})")
    print("=" * 64)
    print(f"  Folds          : {overall.n_folds}")
    print(f"  Total trades   : {overall.n_trades}")
    print(f"  Hit rate       : {overall.hit_rate:.1%}")
    print(f"  Mean R (net)   : {overall.mean_r:+.3f}")
    print(f"  Total R (net)  : {overall.total_r:+.2f}  "
          f"(gross {gross_total:+.2f}, cost drag {total_friction:.2f} R)")
    print(f"  Sharpe (ann.)  : {overall.sharpe:+.2f}")
    print(f"  Max drawdown   : {overall.max_dd:.2f} R")
    print(f"  Profit factor  : {overall.profit_factor:.2f}")
    print(f"  Expectancy R   : {overall.expectancy_r:+.4f}")
    print("=" * 64)

    if overall.fold_stats:
        print("\nPer-fold breakdown:")
        print(
            f"  {'Fold':>4}  {'Start':>12}  {'End':>12}  "
            f"{'Trades':>6}  {'Hit%':>5}  {'MeanR':>6}  {'TotalR':>7}"
        )
        for fold_stats in overall.fold_stats:
            print(
                f"  {fold_stats.fold:>4}  {str(fold_stats.start_date.date()):>12}  "
                f"{str(fold_stats.end_date.date()):>12}  {fold_stats.n_trades:>6}  "
                f"{fold_stats.hit_rate:>4.0%}  {fold_stats.mean_r:>+6.3f}  "
                f"{fold_stats.total_r:>+7.2f}"
            )

    if results.trades:
        print(f"\nTrade log saved -> {bundle.persistence.artifact_path(out_csv)}")
    else:
        log.warning("No trades generated — check min_prob threshold and data quality.")

    return results


def main() -> None:
    """Backward-compatibility wrapper that delegates to the canonical CLI."""
    import sys

    # Side effects that used to run at module level now happen here, once.
    ensure_runtime_dirs()
    setup_logging(level="INFO", json_log_file=str(RUNTIME_PATHS.telemetry_log_file))

    sys.modules.setdefault("screener_v14_modular", sys.modules[__name__])
    from run import main as run_main

    run_main(prog="run.py")


if __name__ == "__main__":
    main()
