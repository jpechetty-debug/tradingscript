"""Versioned synthetic input and deterministic exchange-time bar aggregation."""

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from .money import D

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SESSIONS = FIXTURES / "synthetic_sessions"
IST = ZoneInfo("Asia/Kolkata")
MIN = timedelta(minutes=1)


def stamp(ts, *, key=False):
    return ts.astimezone(timezone.utc).isoformat(timespec="seconds" if key else "milliseconds").replace("+00:00", "Z")


def utc(value):
    ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if ts.utcoffset() != timedelta(0):
        raise ValueError("Expected UTC timestamp")
    return ts


def instant(day, hm):
    return datetime.fromisoformat(f"{day}T{hm}").replace(tzinfo=IST).astimezone(timezone.utc)


def event_time(e):
    field = {"BAR_FINAL": "emitted_ts_utc", "GAP": "gap_end_utc"}.get(e["type"], "exchange_ts_utc")
    return utc(e.get("arrival_ts_utc", e[field]))


def load_session(path, qty=None):
    raw = path.read_bytes()
    meta, *events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if meta["type"] != "META" or not meta["required_instruments"]:
        raise ValueError("META with required instruments must be first")
    supported = {"TRADE", "INDEX_TICK", "GAP", "HEARTBEAT", "CORRECTION", "BAR_FINAL"}
    prev = 0
    for e in events:
        if e["type"] not in supported or type(e["seq"]) is not int or e["seq"] <= prev:
            raise ValueError("Invalid event type or sequence")
        prev = e["seq"]
        event_time(e)
    meta["required_instruments"] = sorted(set(meta["required_instruments"]))
    if qty is not None:
        meta["simulated_qty"] = qty
    if type(meta["simulated_qty"]) is not int or meta["simulated_qty"] < 1:
        raise ValueError("Expected positive simulated quantity")
    manifest = {
        k: meta[k]
        for k in (
            "trade_date_ist",
            "calendar_version",
            "universe_version",
            "warmup_version",
            "fill_model_version",
            "required_instruments",
            "broker_profile",
        )
    }
    manifest.update(
        deployment_mode="synthetic_replay",
        dataset_name=path.stem,
        dataset_hash=hashlib.sha256(raw).hexdigest(),
        fee_model_version=meta["fee_schedule_version"],
        strategy_version=meta.get("strategy_version", "orb15_v1"),
        config_version=meta.get("config_version", "v1"),
    )
    if (
        manifest["fee_model_version"] != "fee_schedule_test_v1"
        or manifest["fill_model_version"] != "trade_limit_5bps_v1"
    ):
        raise ValueError("Unknown fee or fill model")
    return manifest, meta["simulated_qty"], events


class ReplayClock:
    def __init__(self, start):
        self.now = start

    def advance(self, ts):
        self.now = max(ts, self.now)


class BarBuilder:
    def __init__(self):
        self.buffer = defaultdict(list)
        self.closed = set()
        self.turnover = defaultdict(D)
        self.volume = defaultdict(int)

    def trade(self, i, ts, seq, price, qty):
        late = False
        for minutes in (1, 5, 15):
            end = ts.replace(second=0, microsecond=0) + (minutes - ts.minute % minutes) * MIN
            key = i, f"{minutes}m", end
            if key in self.closed:
                late |= minutes == 5
            else:
                self.buffer[key].append((ts, seq, price, qty))
        return late

    def finish(self, i, tf, end):
        key = i, tf, end
        self.closed.add(key)
        trades = sorted(self.buffer.pop(key, []))
        if not trades:
            return None
        prices = [t[2] for t in trades]
        volume = sum(t[3] for t in trades)
        self.turnover[i, tf] += sum(p * q for _, _, p, q in trades)
        self.volume[i, tf] += volume
        return dict(
            open=prices[0],
            high=max(prices),
            low=min(prices),
            close=prices[-1],
            volume=volume,
            vwap=self.turnover[i, tf] / self.volume[i, tf],
        )
