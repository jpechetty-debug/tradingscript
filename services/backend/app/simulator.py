"""Tick-driven position lifecycle and append-only correction accounting."""

from datetime import timedelta

from .money import D, adverse, fees, fixed
from .provider import stamp, utc

ACTIVE = {"WAITING_ENTRY", "OPEN", "PARTIAL_T1"}


class Simulator:
    def __init__(self, emit, fee_version):
        self.emit = emit
        self.fee_version = fee_version
        self.setups = {}
        self.fills = []
        self.effective = {}
        self.summaries = []

    def publish(self, setup, now):
        setup.update(
            current_state="WAITING_ENTRY",
            invalidation_reason=None,
            active_stop_loss=setup["stop_loss"],
            actual_entry_fill=None,
            initial_risk_at_fill=None,
            fee_inclusive_initial_risk=None,
            remaining_qty=0,
            gross_pnl="0.00",
            total_fees="0.00",
            net_pnl="0.00",
            realized_net_r=None,
        )
        self.setups[setup["instrument_id"]] = setup
        self.emit("SETUP_PUBLISHED", setup["business_key"], now, setup, {"state": "WAITING_ENTRY"})

    def transition(self, s, state, ts, reason=None):
        s.update(current_state=state, invalidation_reason=reason)
        self.emit(
            "SETUP_STATE_CHANGED",
            f"state:{s['business_key']}:{state}",
            ts,
            s,
            {"current_state": state, "invalidation_reason": reason},
        )

    def fill(self, s, leg, observed, price, qty, ts):
        buy = (s["bias"] == "LONG") == (leg == "ENTRY")
        breakdown = fees(price, qty, buy)
        key = f"fill:{s['business_key']}:{leg}"
        ordinal = self.emit("FILL_RECORDED", key, ts, s, {"leg_type": leg, "qty": qty, "fill_price": fixed(price)})
        fill = dict(
            business_key=key,
            ordinal=ordinal,
            setup_business_key=s["business_key"],
            leg_type=leg,
            observed_price=fixed(observed),
            fill_price=fixed(price),
            qty=qty,
            exchange_ts_utc=stamp(ts),
            is_bar_ambiguous=False,
            slippage_bps="0.00" if leg.startswith("TARGET") else "5.00",
            charged_fee=breakdown["total"],
            fee_breakdown=breakdown,
            fee_schedule_version=self.fee_version,
        )
        self.fills.append(fill)
        self.effective[key] = (price, D(breakdown["total"]))
        self.reconcile(s)

    def reconcile(self, s):
        gross = cost = D(0)
        remaining = 0
        long = s["bias"] == "LONG"
        for fill in self.fills:
            if fill["setup_business_key"] != s["business_key"]:
                continue
            price, fee = self.effective[fill["business_key"]]
            qty = fill["qty"]
            cost += fee
            if fill["leg_type"] == "ENTRY":
                entry = price
                remaining = qty
                modeled = D(s["modeled_stop_exit"])
                risk = abs(price - modeled) * qty
                s.update(
                    actual_entry_fill=fixed(entry),
                    initial_risk_at_fill=fixed(risk),
                    fee_inclusive_initial_risk=fixed(risk + fee + D(fees(modeled, qty, not long)["total"])),
                )
            else:
                remaining -= qty
                gross += (price - entry) * qty * (1 if long else -1)
                if fill["leg_type"] == "TARGET_1":
                    s["active_stop_loss"] = fixed(entry)
        net = gross - cost
        risk = D(s["initial_risk_at_fill"] or 0)
        s.update(
            remaining_qty=remaining,
            gross_pnl=fixed(gross),
            total_fees=fixed(cost),
            net_pnl=fixed(net),
            realized_net_r=fixed(net / risk, 4) if remaining == 0 and risk else None,
        )

    def trade(self, i, tick, price, ts, close):
        s = self.setups.get(i)
        if not s or s["current_state"] not in ACTIVE or ts <= utc(s["decision_ts_utc"]):
            return
        state = s["current_state"]
        long = s["bias"] == "LONG"
        t1, t2, stop = map(D, (s["target_1"], s["target_2"], s["active_stop_loss"]))
        hit = price >= t1 if long else price <= t1
        stopped = price <= stop if long else price >= stop
        cutoff = utc(s["effective_cutoff_utc"])
        if state == "WAITING_ENTRY":
            if ts >= min(cutoff, utc(s["entry_deadline_utc"])):
                self.transition(s, "UNFILLED_EXPIRED", ts)
            elif stopped or hit:
                self.transition(s, "INVALIDATED", ts, "STOP_BEFORE_ENTRY" if stopped else "TARGET_BEFORE_ENTRY")
            else:
                slipped = adverse(price, tick, long)
                lo, hi = D(s["entry_low"]), D(s["entry_high"])
                if lo <= price <= hi and lo <= slipped <= hi:
                    self.fill(s, "ENTRY", price, slipped, s["simulated_qty"], ts)
                    self.transition(s, "OPEN", ts)
            return
        if ts >= cutoff:
            if ts < close and ts <= cutoff + timedelta(seconds=60):
                leg = "TIME_EXIT" if s["cutoff_source"] == "SESSION_DEFAULT_1515_IST" else "BROKER_CUTOFF_EXIT"
                self.fill(s, leg, price, adverse(price, tick, not long), s["remaining_qty"], ts)
                self.transition(s, leg, ts)
            return
        if stopped:
            leg = "STOP" if state == "OPEN" else "ENTRY_STOP"
            self.fill(s, leg, price, adverse(price, tick, not long), s["remaining_qty"], ts)
            self.transition(s, "STOPPED" if leg == "STOP" else leg, ts)
        elif hit:
            if state == "OPEN":
                self.fill(s, "TARGET_1", price, t1, max(1, s["simulated_qty"] // 2), ts)
                self.transition(s, "PARTIAL_T1" if s["remaining_qty"] else "TARGET_COMPLETE", ts)
            if s["remaining_qty"] and (price >= t2 if long else price <= t2):
                self.fill(s, "TARGET_2", price, t2, s["remaining_qty"], ts)
                self.transition(s, "TARGET_COMPLETE", ts)

    def correct(self, adjustment, seq, ts):
        key = adjustment["target_fill_business_key"]
        fill = next(f for f in self.fills if f["business_key"] == key)
        s = next(s for s in self.setups.values() if s["business_key"] == fill["setup_business_key"])
        if s["current_state"] in ACTIVE:
            raise ValueError("Corrections require terminal setups")
        price, cost = self.effective[key]
        if adjustment["corrected_fill_price"] is not None:
            price = D(adjustment["corrected_fill_price"])
            buy = (s["bias"] == "LONG") == (fill["leg_type"] == "ENTRY")
            cost = D(fees(price, fill["qty"], buy)["total"])
        if adjustment["corrected_fee_breakdown"] is not None:
            cost = D(adjustment["corrected_fee_breakdown"]["total"])
        self.effective[key] = price, cost
        self.emit("OPERATOR_CORRECTION", f"correction:{seq}", ts, s, adjustment)
        self.reconcile(s)
        self.audit(ts)

    def audit(self, ts):
        rows = list(self.setups.values())
        entered = [s for s in rows if s["actual_entry_fill"] is not None]
        resolved = [s for s in entered if s["remaining_qty"] == 0]
        n = len(resolved)
        ratios = [D(s["net_pnl"]) / D(s["initial_risk_at_fill"]) for s in resolved if D(s["initial_risk_at_fill"])]
        revision = len(self.summaries) + 1
        summary = dict(
            revision=revision,
            published_count=len(rows),
            entered_count=len(entered),
            resolved_count=n,
            unfilled_count=sum(s["current_state"] == "UNFILLED_EXPIRED" for s in rows),
            invalidated_count=sum(s["current_state"] == "INVALIDATED" for s in rows),
            unresolved_count=len(entered) - n,
            zero_pnl_count=sum(D(s["net_pnl"]) == 0 for s in resolved),
            win_rate_pct=fixed(D(100) * sum(D(s["net_pnl"]) > 0 for s in resolved) / n) if n else None,
            expectancy_r=fixed(sum(ratios) / n, 4) if n and len(ratios) == n else None,
            ambiguity_count=0,
            data_gap_notes="Partial realized totals" if len(entered) > n else None,
        )
        for field, key in (
            ("gross_pnl_total", "gross_pnl"),
            ("fees_total", "total_fees"),
            ("net_pnl_total", "net_pnl"),
        ):
            summary[field] = fixed(sum(D(s[key]) for s in entered))
        self.summaries.append(summary)
        self.emit("AUDIT_FINALIZED", f"audit:rev:{revision}", ts, None, {"revision": revision})
