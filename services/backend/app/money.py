"""Exact quantities, component fees and adversely rounded ORB levels."""

import json
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path

D = Decimal
SHARED = Path(__file__).resolve().parents[3] / "shared"
SCHEDULE = json.loads((SHARED / "fee_schedule_test_v1.json").read_text())


def fixed(value, places=2):
    return format(D(value).quantize(D(1).scaleb(-places), rounding=ROUND_HALF_UP), "f")


def tick_round(value, tick, up):
    return (value / tick).to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR) * tick


def adverse(price, tick, buy):
    return tick_round(price * (D("1.0005") if buy else D("0.9995")), tick, buy)


def fees(price, qty, buy):
    turnover = price * qty
    parts = {
        "brokerage": fixed(SCHEDULE["brokerage_flat_per_leg"] if qty else 0),
        "stt": fixed(0 if buy else turnover * D(SCHEDULE["stt_sell_pct"])),
        "exchange_txn": fixed(turnover * D(SCHEDULE["exchange_txn_pct"])),
        "sebi_fee": fixed(turnover * D(SCHEDULE["sebi_fee_pct"])),
        "stamp_duty": fixed(turnover * D(SCHEDULE["stamp_duty_buy_pct"]) if buy else 0),
    }
    parts["gst"] = fixed(sum(D(parts[k]) for k in SCHEDULE["gst_taxable_components"]) * D(SCHEDULE["gst_pct"]))
    parts["total"] = fixed(sum(map(D, parts.values())))
    return parts


def sizing(
    *,
    deployment_mode,
    bias,
    capital,
    risk_pct,
    worst_modeled_entry,
    modeled_stop_exit,
    fee_schedule_version,
    margin_profile=None,
):
    capital, pct, entry, stop = map(D, (capital, risk_pct, worst_modeled_entry, modeled_stop_exit))
    if not all(v.is_finite() for v in (capital, pct, entry, stop)) or capital < 0 or not 0 <= pct <= 100:
        raise ValueError("Invalid capital or risk percentage")
    if min(entry, stop) <= 0 or entry == stop or bias not in ("LONG", "SHORT"):
        raise ValueError("Invalid entry, stop or bias")
    if fee_schedule_version != SCHEDULE["fee_schedule_version"]:
        raise ValueError("Unknown fee schedule")
    buy = bias == "LONG"
    if not buy and deployment_mode == "live_monitored" and margin_profile is None:
        return dict.fromkeys(
            ("qty", "planned_loss_excl_fees", "estimated_round_trip_fee", "required_capital", "binding_constraint")
        ) | {"status": "QUANTITY_UNAVAILABLE_UNVERIFIED_SHORT_MARGIN"}
    if deployment_mode != "synthetic_replay" or margin_profile not in (
        (None,) if buy else ("UNLEVERED_1X_SIM", "MIS_20PCT_SIM")
    ):
        raise ValueError("Unsupported deployment or margin profile")
    unit_capital = entry * (D(".20") if margin_profile == "MIS_20PCT_SIM" else 1)
    unit_risk = abs(entry - stop)
    budget = capital * pct / 100

    def round_trip(q):
        return D(fees(entry, q, buy)["total"]) + D(fees(stop, q, not buy)["total"])

    cap = int(capital / unit_capital)
    lo, hi = 0, min(cap + 1, int(budget / unit_risk))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid * unit_risk + round_trip(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    qty = min(cap, lo)
    return dict(
        qty=qty,
        planned_loss_excl_fees=fixed(qty * unit_risk),
        estimated_round_trip_fee=fixed(round_trip(qty)),
        required_capital=fixed(qty * unit_capital),
        binding_constraint="RISK" if lo <= cap else "CAPITAL",
        status="OK",
    )


def levels(close, bar_low, bar_high, atr, tick, long):
    lo = tick_round(close * D(".999"), tick, True)
    hi = tick_round(close * D("1.001"), tick, False)
    if lo > hi:
        raise ValueError("ENTRY_BAND_COLLAPSED")
    mid = (lo + hi) / 2
    worst = hi if long else lo
    raw = max(bar_low, mid - atr) if long else min(bar_high, mid + atr)
    stop = tick_round(raw, tick, long)
    if not D(".0035") <= abs(mid - stop) / mid <= D(".015"):
        raise ValueError("STOP_DIST_OUT_OF_BOUNDS")
    modeled = adverse(stop, tick, not long)
    risk = abs(worst - modeled)
    direction = 1 if long else -1
    t1, t2 = [tick_round(worst + direction * multiple * risk, tick, long) for multiple in (D("1.5"), D("2.5"))]
    if not (stop < lo <= hi < t1 < t2 if long else t2 < t1 < lo <= hi < stop):
        raise ValueError("INVALID_PRICE_ORDER")
    rr = abs(t1 - worst) / risk
    if rr < D("1.5"):
        raise ValueError("INSUFFICIENT_WORST_ENTRY_RR")
    values = dict(
        entry_low=lo,
        entry_high=hi,
        worst_modeled_entry=worst,
        stop_loss=stop,
        modeled_stop_exit=modeled,
        planned_modeled_risk_per_share=risk,
        target_1=t1,
        target_2=t2,
    )
    return {k: fixed(v) for k, v in values.items()} | {"planned_t1_rr": fixed(rr, 3)}, rr
