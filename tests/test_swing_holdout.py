from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from core import swing_replay
from core.backtest import SWING_COST_MODEL
from core.config import CONFIG
from core.swing_holdout import compare, trading_sessions, validate_inputs
from scripts.compare_swing_holdout import DEFAULT_CRITERIA, evaluate_results, load_criteria, sha256


def write_bundle(path: Path, *, rotate: bool = False, late: bool = False, revised: bool = False,
                 missing_carry: bool = False, missing_warmup: bool = False) -> None:
    first, second = "2026-10-05", "2026-10-06"
    membership = []
    for day, ticker in ((first, "KEEP.NS"), (second, "NEXT" if rotate else "KEEP")):
        membership.append(dict(session=day, ticker=ticker, source="fixture-membership",
                               published_at=f"{day}T08:00:00+05:30",
                               ingested_at=f"{day}T{'11:00' if late and day == first else '08:30'}:00+05:30"))
    pd.DataFrame(membership).to_csv(path / "membership.csv", index=False)
    dates = ("2026-10-01", first, second)
    prices = []
    for day in dates:
        for ticker in ("^NSEI", "KEEP", "NEXT"):
            if missing_carry and day == second and ticker == "KEEP":
                continue
            if missing_warmup and day == dates[0] and ticker == "KEEP":
                continue
            observed = "2026-10-07" if revised and day == first and ticker == "KEEP" else day
            prices.append(dict(session=day, ticker=ticker, source="fixture-price",
                               published_at=f"{day}T16:00:00+05:30", ingested_at=f"{observed}T17:00:00+05:30",
                               Open=100, High=112, Low=99, Close=103, Volume=10_000_000))
    pd.DataFrame(prices).to_csv(path / "prices.csv", index=False)


def validate(path: Path):
    sessions = trading_sessions("2026-10-05", "2026-10-06")
    return sessions, validate_inputs(path, sessions, benchmark="^NSEI", expected_members=1, min_prior_bars=1)


@pytest.mark.parametrize(("case", "day_index", "field", "expected"), [
    ({"late": True}, 0, "known_members", 0),
    ({"revised": True}, 0, "missing_members", ["KEEP.NS"]),
    ({"rotate": True, "missing_carry": True}, 1, "missing_carry_prices", ["KEEP.NS"]),
    ({"missing_warmup": True}, 0, "members_missing_prior_bars", ["KEEP.NS"]),
])
def test_input_gate_reports_the_affected_session(tmp_path, case, day_index, field, expected):
    write_bundle(tmp_path, **case)
    sessions, inputs = validate(tmp_path)

    assert inputs.coverage[day_index][field] == expected
    assert inputs.blockers
    with pytest.raises(ValueError, match="unresolved membership or price"):
        compare(inputs, sessions, {})


@pytest.mark.parametrize("rotate", [False, True])
def test_replay_scores_dated_members_and_compares_one_change_after_costs(tmp_path, monkeypatch, rotate):
    write_bundle(tmp_path, rotate=rotate)
    sessions, inputs = validate(tmp_path)
    assert inputs.blockers == []
    monkeypatch.setattr(swing_replay, "add_indicators", lambda frame, _: frame.assign(ATR=2., EMA_200=100.))
    monkeypatch.setattr(swing_replay, "classify_regime", lambda *args, **kwargs: SimpleNamespace(label="BULL"))
    monkeypatch.setattr(swing_replay, "compute_breadth", lambda *args: .6)
    monkeypatch.setattr(swing_replay, "compute_sector_rs", lambda *args: {})
    calls = []

    def score_universe(**kwargs):
        config = kwargs["config"]
        names = set(kwargs["processed"])
        calls.append((config, names))
        if config.SWING_BREAKOUT_RVOL == 1.2 and "KEEP.NS" in names:
            return [SimpleNamespace(ticker="KEEP", sector="Fixture", strategy_id="SWING_BREAKOUT_V1",
                                    signal_time=kwargs["now"].isoformat(), is_watchlist=False, entry=100.,
                                    entry_min=99., entry_max=101., stop=95., t1=110., t2=115.,
                                    time_stop_bars=10, composite=80., prob_win=.7, expectancy_r=1.)]
        return []

    monkeypatch.setattr(swing_replay, "score_universe", score_universe)
    base = replace(CONFIG, BENCHMARK="^NSEI", SWING_SETUP_ENABLED=True, INTRADAY_ENABLED=False,
                   SWING_MIN_RR=2., SWING_BREAKOUT_RVOL=1.2, CAPITAL_INR=1_000_000., RISK_PER_TRADE_INR=2_000.)
    plan = {"baseline": asdict(base), "variant": {"field": "SWING_BREAKOUT_RVOL", "value": 1.3},
            "cost_model": asdict(SWING_COST_MODEL)}

    results = compare(inputs, sessions, plan)

    expected_names = [{"^NSEI", "KEEP.NS"}, {"^NSEI", "NEXT.NS" if rotate else "KEEP.NS"}]
    assert [names for _, names in calls] == expected_names * 2
    assert replace(calls[0][0], SWING_BREAKOUT_RVOL=1.3) == calls[2][0]
    assert results["variant"]["trade_count"] == 0
    assert results["variant"]["net_return"] == 0.
    assert results["variant"]["max_drawdown"] == 0.
    assert results["baseline"]["trade_count"] == (0 if rotate else 1)
    if rotate:
        assert results["baseline"]["diagnostics"]["not_a_member_at_entry"] == 1
    else:
        assert 0. < results["baseline"]["net_return"] < 0.004


def test_holdout_calendar_includes_special_session():
    dates = trading_sessions("2026-10-05", "2026-11-25")
    assert len(dates) == 36
    assert pd.Timestamp("2026-11-08") in dates
    assert pd.Timestamp("2026-11-24") not in dates


@pytest.mark.parametrize(("variant_trades", "variant_drawdown", "variant_return", "status"), [
    (99, -.05, .02, "INCONCLUSIVE_SAMPLE"),
    (100, -.0501, .02, "DRAWDOWN_LIMIT_EXCEEDED"),
    (100, -.05, .01, "VARIANT_DID_NOT_MEET_RETURN_CRITERION"),
    (101, -.04, .02, "VARIANT_MET_REVIEW_CRITERIA"),
])
def test_frozen_evidence_criteria_use_each_arm_and_compare_after_costs(variant_trades, variant_drawdown, variant_return, status):
    criteria, _ = load_criteria(DEFAULT_CRITERIA, sha256(DEFAULT_CRITERIA.with_name("swing-holdout-v1.json")))
    report = evaluate_results({
        "baseline": {"trade_count": 100, "net_return": .01, "max_drawdown": -.05},
        "variant": {"trade_count": variant_trades, "net_return": variant_return, "max_drawdown": variant_drawdown},
    }, criteria)
    assert report["status"] == status
    assert report["arms"]["baseline"] == {"minimum_sample_met": True, "drawdown_limit_met": True}
    assert report["closed_trade_count_change"] == variant_trades - 100
    assert report["net_return_change"] == pytest.approx(variant_return - .01)
    assert report["drawdown_magnitude_change"] == pytest.approx(abs(variant_drawdown) - .05)


def test_frozen_evidence_criteria_reject_an_unbound_plan():
    with pytest.raises(ValueError, match="do not match"):
        load_criteria(DEFAULT_CRITERIA, "0" * 64)
