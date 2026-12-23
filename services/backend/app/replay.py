import hashlib
import heapq
import json
from collections import defaultdict
from datetime import timedelta

from .money import D, fixed
from .orb import evaluate
from .provider import FIXTURES, IST, MIN, BarBuilder, ReplayClock, event_time, instant, load_session, stamp, utc
from .simulator import ACTIVE, Simulator


def reference(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


class Replay:
    def __init__(self, path, qty=None):
        self.manifest, self.qty, self.inputs = load_session(path, qty)
        self.day = self.manifest["trade_date_ist"]
        self.required = self.manifest["required_instruments"]
        calendar = reference("nse_calendar_2026")[self.manifest["calendar_version"]][self.day]
        if calendar["session_type"] != "STANDARD":
            raise ValueError("Only standard synthetic sessions are supported")
        self.open, self.close = (instant(self.day, calendar[k]) for k in ("open", "close"))
        members = reference("nifty50_universe_v1")[self.manifest["universe_version"]]
        self.instruments = {
            i: members[i]
            for i in self.required
            if members[i]["effective_from"] <= self.day <= members[i]["effective_to"]
        }
        if sorted(self.instruments) != self.required:
            raise ValueError("Instrument outside effective membership")
        self.seed = reference("warmup_v1")[self.manifest["warmup_version"]][self.day]
        self.previous = {i: D(self.seed[i]["prior_close_adj"]) for i in self.required}
        self.atr = {i: D(self.seed[i]["seed_atr_14"]) for i in self.required}
        self.blocked = {i: [utc(t) for t in self.seed[i].get("blocking_events", [])] for i in self.required}
        self.cutoff = instant(self.day, "15:15")
        self.cutoff_source = "SESSION_DEFAULT_1515_IST"
        profile = self.manifest["broker_profile"]
        if profile and instant(self.day, profile["cutoff_ist"]) < self.cutoff:
            self.cutoff = instant(self.day, profile["cutoff_ist"])
            self.cutoff_source = profile["name"]
        self.clock = ReplayClock(self.open)
        self.phase, self.health = "PRE_OPEN", "REPLAY"
        self.events, self.rejections, self.indices, self.bars = [], [], [], []
        self.sim = Simulator(self.emit, self.manifest["fee_model_version"])
        self.builder = BarBuilder()
        self.opening, self.batch, self.gaps = defaultdict(list), defaultdict(dict), defaultdict(list)
        self.closed, self.seen = set(), set()
        self.last_trade, self.prices, self.stale = {}, {}, {}
        self.last_data = None
        self.ordinal = 0
        self.timers = []
        for n in range(5, int((self.close - self.open) / MIN) + 1, 5):
            end = self.open + n * MIN
            self.timer(end + timedelta(seconds=2), "batch", stamp(end))
        for hm, phase in (
            ("09:15", "OPENING_RANGE"),
            ("09:30", "ACTIVE_WINDOW"),
            ("14:00", "MONITOR_ONLY"),
            ("15:30", "RECONCILED"),
        ):
            self.timer(instant(self.day, hm), "phase", phase)
        self.timer(min(self.cutoff + timedelta(seconds=60, milliseconds=1), self.close), "unresolved", "")
        self.timer(self.close + timedelta(seconds=2), "summary", "")

    @staticmethod
    def slot(end):
        return end.astimezone(IST).strftime("%H:%M")

    def timer(self, ts, kind, key):
        heapq.heappush(self.timers, (ts, kind, key))

    def emit(self, kind, key, ts, setup, payload):
        if kind not in ("RUN_CONTROL", "FEED_HEALTH"):
            self.ordinal += 1
        self.events.append(
            dict(
                ordinal=self.ordinal,
                business_key=key,
                event_type=kind,
                exchange_ts_utc=stamp(ts),
                setup_business_key=setup["business_key"] if setup else None,
                payload=payload,
            )
        )
        return self.ordinal

    def reject(self, i, end, reason, evidence):
        key = f"reject:ORB_15:{i}:{stamp(end, key=True)}:{reason}"
        self.rejections.append(
            dict(
                business_key=key,
                instrument_id=i,
                bar_end_utc=stamp(end),
                strategy_code="ORB_15",
                reason_code=reason,
                inputs=evidence,
            )
        )
        self.emit("RULE_REJECTED", key, self.clock.now, None, {"reason_code": reason, "instrument_id": i})

    def overlap(self, i, end):
        return any(a < end and b >= end - 5 * MIN for a, b in self.gaps[i])

    def close_batch(self, end):
        if end in self.closed:
            return
        self.closed.add(end)
        batch = self.batch.pop(end, {})
        candidates = []
        for i in self.required:
            if i not in batch:
                self.emit(
                    "BATCH_INSTRUMENT_MISSING",
                    f"batch_missing:{i}:{stamp(end, key=True)}",
                    self.clock.now,
                    None,
                    {"instrument_id": i, "bar_end_utc": stamp(end)},
                )
            elif batch[i]:
                result = evaluate(self, i, end, batch[i])
                if result:
                    candidates.append(result)
        for _, s in sorted(candidates):
            i = s["instrument_id"]
            same_sector = sum(
                row["sector"] == s["sector"] and row["current_state"] in ACTIVE for row in self.sim.setups.values()
            )
            reason = None
            if i in self.sim.setups:
                reason = "CAP_INSTRUMENT"
            elif same_sector >= 2:
                reason = "CAP_SECTOR"
            elif len(self.sim.setups) >= 5:
                reason = "CAP_SESSION"
            if reason:
                self.reject(i, end, reason, s["rule_evidence"])
            else:
                self.sim.publish(s, self.clock.now)
                self.timer(min(utc(s["entry_deadline_utc"]), self.cutoff), "expire", i)

    def fire(self):
        ts, kind, key = heapq.heappop(self.timers)
        self.clock.advance(ts)
        if kind == "batch":
            self.close_batch(utc(key))
        elif kind == "phase":
            self.phase = key
            self.emit("SESSION_PHASE", f"phase:{self.day}:{key}", ts, None, {"phase": key})
        elif kind == "expire":
            s = self.sim.setups[key]
            if s["current_state"] == "WAITING_ENTRY":
                self.sim.transition(s, "UNFILLED_EXPIRED", ts)
        elif kind == "unresolved":
            for s in self.sim.setups.values():
                if s["current_state"] in ("OPEN", "PARTIAL_T1"):
                    self.sim.transition(s, "DATA_UNRESOLVED", ts)
        elif kind == "summary":
            self.sim.audit(ts)

    def process(self, e):
        kind = e["type"]
        i = e.get("instrument_id", "ALL")
        if i != "ALL" and i not in self.instruments:
            raise ValueError("Unknown instrument")
        if kind in ("TRADE", "INDEX_TICK"):
            if e["source_event_id"] in self.seen:
                return
            self.seen.add(e["source_event_id"])
        ts = utc(e.get("exchange_ts_utc") or e.get("bar_end_utc") or e["gap_end_utc"])
        self.last_data = max(ts, self.last_data or ts)
        if kind in ("TRADE", "HEARTBEAT"):
            for member in list(self.stale):
                if i in (member, "ALL") and ts > self.stale[member]:
                    del self.stale[member]
            self.feed_health(e["seq"])
        if kind == "TRADE":
            price, qty = D(e["price"]), e["trade_qty"]
            if price <= 0 or type(qty) is not int or qty <= 0:
                raise ValueError("Invalid trade")
            if self.open <= ts < self.close and self.builder.trade(i, ts, e["seq"], price, qty):
                self.emit("LATE_TICK_DROPPED", f"late:{e['source_event_id']}", ts, None, {"instrument_id": i})
            if ts >= self.last_trade.get(i, self.open) and ts < self.close:
                self.last_trade[i], self.prices[i] = ts, fixed(price)
                self.sim.trade(i, D(self.instruments[i]["tick_size"]), price, ts, self.close)
        elif kind == "INDEX_TICK":
            ltp, prev = D(e["ltp"]), D(e["prior_close"])
            if prev <= 0 or ltp <= 0:
                raise ValueError("Invalid index price")
            self.indices.append(
                dict(
                    index_id=e["index_id"],
                    ts=ts,
                    ltp=ltp,
                    prior_close=prev,
                    ret=(ltp - prev) * 100 / prev,
                    is_complete=e.get("is_complete", True),
                )
            )
        elif kind == "BAR_FINAL":
            tf = e["tf"]
            if (
                tf not in ("1m", "5m", "15m")
                or ts <= self.open
                or ts > self.close
                or (ts - self.open) % (int(tf[:-1]) * MIN)
                or utc(e["emitted_ts_utc"]) < ts
            ):
                raise ValueError("Invalid bar boundary or emission time")
            if (i, tf, ts) in self.builder.closed:
                return
            if tf == "5m" and ts in self.closed:
                self.builder.closed.add((i, tf, ts))
                self.builder.buffer.pop((i, tf, ts), None)
                self.emit(
                    "LATE_BAR_FINAL_IGNORED",
                    f"late_bar:{i}:{stamp(ts, key=True)}",
                    self.clock.now,
                    None,
                    {"instrument_id": i, "bar_end_utc": stamp(ts)},
                )
                return
            bar = self.builder.finish(i, tf, ts)
            self.bars.append(
                dict(
                    instrument_id=i,
                    tf=tf,
                    bar_end_utc=stamp(ts),
                    bar_start_utc=stamp(ts - int(tf[:-1]) * MIN),
                    volume=bar["volume"] if bar else 0,
                    is_complete=bool(bar),
                    has_gap=self.overlap(i, ts),
                    vwap_mode="trade_vwap",
                    **{
                        k: fixed(bar[k], 4 if k == "vwap" else 2) if bar else None
                        for k in ("open", "high", "low", "close", "vwap")
                    },
                )
            )
            if tf == "5m":
                self.batch[ts][i] = bar
                if len(self.batch[ts]) == len(self.required):
                    self.close_batch(ts)
        elif kind == "GAP":
            a, b = utc(e["gap_start_utc"]), utc(e["gap_end_utc"])
            for member in self.required if i == "ALL" else [i]:
                self.gaps[member].append((a, b))
                self.stale[member] = max(b, self.stale.get(member, b))
                s = self.sim.setups.get(member)
                if s and s["current_state"] in ACTIVE:
                    waiting = s["current_state"] == "WAITING_ENTRY"
                    self.sim.transition(
                        s,
                        "INVALIDATED" if waiting else "DATA_UNRESOLVED",
                        self.clock.now,
                        "GAP_BEFORE_ENTRY" if waiting else None,
                    )
            self.feed_health(e["seq"])
        elif kind == "CORRECTION":
            self.sim.correct(e["adjustment_json"], e["seq"], ts)

    def feed_health(self, seq):
        health = "STALE" if self.stale else "REPLAY"
        if health != self.health:
            self.health = health
            self.emit("FEED_HEALTH", f"health:{seq}", self.clock.now, None, {"feed_health": health})

    def steps(self):
        """Each yield is a checkpoint recoverable from the input file and step count."""
        for event in self.inputs:
            arrival = event_time(event)
            while self.timers and self.timers[0][0] <= arrival:
                self.fire()
                yield
            self.clock.advance(arrival)
            self.process(event)
            yield
        while self.timers:
            self.fire()
            yield

    def run(self):
        for _ in self.steps():
            pass
        return self

    def export(self):
        from .canonical import export

        return export(self)

    def canonical_bytes(self):
        return (json.dumps(self.export(), sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()

    def digest(self):
        return hashlib.sha256(self.canonical_bytes()).hexdigest()
