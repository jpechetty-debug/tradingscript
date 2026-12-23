import hashlib
import json
from datetime import timedelta

import pytest

from services.backend.app.money import D, SHARED, sizing
from services.backend.app.orb import deadline
from services.backend.app.provider import BarBuilder, ReplayClock, SESSIONS, instant, utc
from services.backend.app.replay import Replay


def run(name, qty=None):
    return Replay(SESSIONS / (name + ".jsonl"), qty).run()


GOLDENS = sorted(SESSIONS.glob("*.expected.json"))


def test_fixture_inventory():
    assert len(list(SESSIONS.glob("*.jsonl"))) == 15
    assert len(GOLDENS) == 16


@pytest.mark.parametrize("expected", GOLDENS, ids=lambda p: p.name)
def test_golden_and_independent_second_run(expected):
    name, *variant = expected.name.removesuffix(".expected.json").split(".")
    qty = int(variant[0][3:]) if variant else None
    first, second = run(name, qty), run(name, qty)
    assert first.canonical_bytes() == expected.read_bytes()
    assert second.digest() == hashlib.sha256(expected.read_bytes()).hexdigest()
    for a in first.sim.summaries:
        assert a["entered_count"] == a["resolved_count"] + a["unresolved_count"]
        assert a["published_count"] == a["entered_count"] + a["unfilled_count"] + a["invalidated_count"]


@pytest.mark.parametrize(
    "v", json.loads((SHARED / "sizing_test_vectors.json").read_text())["vectors"], ids=lambda v: v["id"]
)
def test_shared_sizing(v):
    assert sizing(**v["inputs"]) == v["expected"]


@pytest.mark.parametrize(
    "name,prices,fees,net,risk,all_risk,net_r",
    [
        (
            "orb_icicibank_t1_entry_stop",
            ["1295.40", "1309.30", "1294.75"],
            ["23.60", "39.97", "39.78"],
            "559.15",
            "785.00",
            "864.39",
            "0.7123",
        ),
        (
            "orb_infy_short_t1_entry_stop",
            ["1499.70", "1482.30", "1500.45"],
            ["61.09", "23.60", "23.60"],
            "724.21",
            "960.00",
            "1044.69",
            "0.7544",
        ),
    ],
)
def test_reference_ledger(name, prices, fees, net, risk, all_risk, net_r):
    r = run(name)
    assert [f["fill_price"] for f in r.sim.fills] == prices
    assert [f["charged_fee"] for f in r.sim.fills] == fees
    s = next(iter(r.sim.setups.values()))
    assert (s["net_pnl"], s["initial_risk_at_fill"], s["fee_inclusive_initial_risk"], s["realized_net_r"]) == (
        net,
        risk,
        all_risk,
        net_r,
    )


def test_deadline_ceiling_and_timers_without_ticks():
    day = "2026-11-20"
    assert deadline(day, instant(day, "13:55")) == instant(day, "14:00")
    r = run("entry_below_band_long")
    assert not r.sim.fills
    assert (
        next(e["exchange_ts_utc"] for e in r.events if e["event_type"] == "SETUP_STATE_CHANGED")
        == "2026-11-20T04:20:00.000Z"
    )
    a = run("zero_setup_day").sim.summaries[0]
    assert a["published_count"] == 0 and a["win_rate_pct"] is a["expectancy_r"] is None


def test_tie_breaking_survives_reversed_arrival_order():
    name = "caps_and_tiebreak_6_candidates"
    a = run(name)
    b = Replay(SESSIONS / (name + ".jsonl"))
    indices = [
        j for j, e in enumerate(b.inputs) if e["type"] == "BAR_FINAL" and e["bar_end_utc"].endswith("04:05:00.000Z")
    ]
    finals = [b.inputs[j] for j in indices]
    for j, e in zip(indices, reversed(finals)):
        b.inputs[j] = e | {"seq": b.inputs[j]["seq"]}
    b.run()
    assert list(a.sim.setups) == list(b.sim.setups)
    assert len(a.sim.setups) == 5
    assert {r["reason_code"] for r in b.rejections} == {"CAP_INSTRUMENT", "CAP_SECTOR", "CAP_SESSION"}


def test_timeout_boundary_and_gap():
    r = run("dedupe_reordered_and_gap")
    s = next(iter(r.sim.setups.values()))
    assert s["decision_ts_utc"] == "2026-11-20T04:05:02.000Z"
    assert r.sim.fills[0]["exchange_ts_utc"] == "2026-11-20T04:05:02.001Z"
    assert s["current_state"] == "DATA_UNRESOLVED"
    assert {"LATE_TICK_DROPPED", "BATCH_INSTRUMENT_MISSING", "LATE_BAR_FINAL_IGNORED"} <= {
        e["event_type"] for e in r.events
    }
    assert [e["payload"]["feed_health"] for e in r.events if e["event_type"] == "FEED_HEALTH"] == ["STALE", "REPLAY"]
    assert [j["reason_code"] for j in r.rejections] == ["FEED_GAP_SUPPRESSED"]


def test_bar_builder_half_open_reordering_and_clock():
    b = BarBuilder()
    ts = utc("2026-11-20T04:00:00Z")
    clock = ReplayClock(ts)
    clock.advance(ts - timedelta(milliseconds=1))
    assert clock.now == ts
    for seq, sec, price in [(1, 0, 11), (2, -1, 9), (3, -2, 8)]:
        assert not b.trade("i", ts + timedelta(seconds=sec), seq, D(price), 1)
    bar = b.finish("i", "5m", ts)
    assert (bar["open"], bar["close"], bar["volume"], bar["vwap"]) == (8, 9, 2, D("8.5"))
    assert b.trade("i", ts - timedelta(seconds=3), 4, D(99), 1)
    assert b.finish("i", "5m", ts + timedelta(minutes=5))["vwap"] == D(28) / 3


def test_correction_is_additive():
    r = run("post_terminal_correction")
    assert [a["net_pnl_total"] for a in r.sim.summaries] == ["559.15", "549.15", "554.15"]
    assert r.sim.fills[0]["charged_fee"] == "23.60"
    assert r.sim.fills[0]["fill_price"] == "1295.40"


@pytest.mark.parametrize("qty,legs", [(1, [1, 1]), (3, [3, 1, 2])])
def test_odd_lot(qty, legs):
    assert [f["qty"] for f in run("odd_lot_and_one_share", qty).sim.fills] == legs


def test_cutoff_and_invalidation_precedence():
    r = run("session_cutoff_and_missing_price")
    assert {s["current_state"] for s in r.sim.setups.values()} == {"TIME_EXIT", "DATA_UNRESOLVED"}
    assert r.sim.fills[-1]["leg_type"] == "TIME_EXIT"
    assert run("earlier_broker_cutoff").sim.fills[-1]["leg_type"] == "BROKER_CUTOFF_EXIT"
    reasons = {s["invalidation_reason"] for s in run("invalidation_and_expiry").sim.setups.values()}
    assert reasons == {None, "STOP_BEFORE_ENTRY", "TARGET_BEFORE_ENTRY", "GAP_BEFORE_ENTRY"}


def test_first_failing_gate_and_warmup():
    path = SESSIONS / "warmup_19_samples_blocked.jsonl"
    r = Replay(path)
    r.inputs = [e for e in r.inputs if e["type"] != "INDEX_TICK"]
    r.run()
    assert {x["reason_code"] for x in r.rejections} == {"MISSING_INDEX_OBSERVATION"}
    assert run(path.stem).rejections[0]["reason_code"] == "INSUFFICIENT_RELVOL_SAMPLES"
