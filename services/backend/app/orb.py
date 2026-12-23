from datetime import timedelta

from .money import D, fixed, levels
from .provider import instant, stamp


def deadline(day, end):
    return min(end + timedelta(minutes=15), instant(day, "14:00"))


def evaluate(replay, i, end, bar):
    """Update ATR on each complete bar and return a ranked breakout or first rejection."""
    seed = replay.seed[i]
    prev = replay.previous[i]
    high, low, close = (bar[k] for k in ("high", "low", "close"))
    atr = (13 * replay.atr[i] + max(high - low, abs(high - prev), abs(low - prev))) / 14
    replay.atr[i], replay.previous[i] = atr, close
    if end <= replay.open + timedelta(minutes=15):
        replay.opening[i].append(bar)
        return
    opening = replay.opening[i]
    if len(opening) != 3 or end > replay.open + timedelta(hours=2):
        return
    orb_high, orb_low = max(b["high"] for b in opening), min(b["low"] for b in opening)
    long = prev <= orb_high < close
    if not long and not (prev >= orb_low > close):
        return
    slot = replay.slot(end)
    ref = max(
        (o for o in replay.indices if o["ts"] <= end and o["index_id"] == "NIFTY_50" and o["is_complete"]),
        key=lambda o: o["ts"],
        default=None,
    )
    baseline = seed["slots"].get(slot, {})
    mean, count = D(baseline.get("mean_vol_20", "0")), baseline.get("sample_count", 0)
    evidence = dict(
        prev_close=fixed(prev),
        orb_high=fixed(orb_high),
        orb_low=fixed(orb_low),
        trigger_close=fixed(close),
        trigger_bar_low=fixed(low),
        trigger_bar_high=fixed(high),
        vwap=fixed(bar["vwap"], 4),
        bar_volume=bar["volume"],
        mean_vol_20=fixed(mean, 4),
        rel_vol_samples=count,
        atr_14=fixed(atr, 4),
        nifty50_ret_pct=fixed(ref["ret"], 4) if ref else None,
        warmup_version=replay.manifest["warmup_version"],
    )

    def reject(reason):
        replay.reject(i, end, reason, evidence)

    if replay.overlap(i, end):
        return reject("FEED_GAP_SUPPRESSED")
    if any(t <= replay.clock.now for t in replay.blocked[i]):
        return reject("CORPORATE_EVENT_BLOCKED")
    if ref is None:
        return reject("MISSING_INDEX_OBSERVATION")
    if end - ref["ts"] > timedelta(seconds=10):
        return reject("STALE_INDEX_OBSERVATION")
    if mean <= 0 or count != 20:
        return reject("INSUFFICIENT_RELVOL_SAMPLES")
    rel = D(bar["volume"]) / mean
    evidence["rel_vol_20"] = fixed(rel, 4)
    direction = 1 if long else -1
    if direction * ref["ret"] < D("-1.2"):
        return reject("REGIME_FILTER")
    if direction * ref["ret"] < D("-.3"):
        return reject("INDEX_GATE")
    if direction * (close - bar["vwap"]) <= 0:
        return reject("VWAP_GATE")
    if rel < 2:
        return reject("RELVOL_THRESHOLD")
    try:
        prices, rr = levels(close, low, high, atr, D(replay.instruments[i]["tick_size"]), long)
    except ValueError as error:
        return reject(str(error))
    item = replay.instruments[i]
    setup = dict(
        business_key=f"setup:ORB_15:{i}:{stamp(end, key=True)}",
        instrument_id=i,
        symbol=item["symbol"],
        sector=item["sector"],
        strategy_code="ORB_15",
        bias="LONG" if long else "SHORT",
        **prices,
        simulated_qty=replay.qty,
        entry_deadline_utc=stamp(deadline(replay.day, end)),
        effective_cutoff_utc=stamp(replay.cutoff),
        cutoff_source=replay.cutoff_source,
        rule_evidence=evidence,
        exchange_ts_utc=stamp(end),
        decision_ts_utc=stamp(replay.clock.now),
    )
    return (-rr, -rel, i, "ORB_15"), setup
