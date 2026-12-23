import Decimal from "decimal.js";
import schedule from "../../../../shared/fee_schedule_test_v1.json";

const D = Decimal.clone({ precision: 28, rounding: Decimal.ROUND_HALF_UP });
export interface Inputs {
  bias: string;
  deployment_mode: string;
  capital: string;
  risk_pct: string;
  worst_modeled_entry: string;
  modeled_stop_exit: string;
  margin_profile: string | null;
  fee_schedule_version: string;
}
function leg(price: Decimal, q: Decimal, buy: boolean) {
  const turnover = price.mul(q);
  const brokerage = new D(q.isZero() ? 0 : schedule.brokerage_flat_per_leg);
  const exchange = turnover.mul(schedule.exchange_txn_pct).toDP(2);
  const sebi = turnover.mul(schedule.sebi_fee_pct).toDP(2);
  const stamp = buy ? turnover.mul(schedule.stamp_duty_buy_pct).toDP(2) : 0;
  const stt = buy ? 0 : turnover.mul(schedule.stt_sell_pct).toDP(2);
  const taxable = brokerage.plus(exchange).plus(sebi);
  return taxable
    .plus(taxable.mul(schedule.gst_pct).toDP(2))
    .plus(stamp)
    .plus(stt);
}
export function sizing(input: Inputs) {
  const capital = new D(input.capital),
    pct = new D(input.risk_pct);
  const entry = new D(input.worst_modeled_entry),
    stop = new D(input.modeled_stop_exit);
  const long = input.bias === "LONG",
    risk = entry.minus(stop).abs();
  if (
    ![capital, pct, entry, stop].every((x) => x.isFinite()) ||
    capital.lt(0) ||
    pct.lt(0) ||
    pct.gt(100) ||
    Decimal.min(entry, stop).lte(0) ||
    risk.isZero() ||
    !["LONG", "SHORT"].includes(input.bias) ||
    input.fee_schedule_version !== schedule.fee_schedule_version
  )
    throw Error("Invalid sizing inputs");
  if (
    !long &&
    input.deployment_mode === "live_monitored" &&
    input.margin_profile === null
  )
    return {
      qty: null,
      planned_loss_excl_fees: null,
      estimated_round_trip_fee: null,
      required_capital: null,
      binding_constraint: null,
      status: "QUANTITY_UNAVAILABLE_UNVERIFIED_SHORT_MARGIN",
    };
  if (
    input.deployment_mode !== "synthetic_replay" ||
    (long
      ? input.margin_profile !== null
      : !["UNLEVERED_1X_SIM", "MIS_20PCT_SIM"].includes(
          input.margin_profile ?? "",
        ))
  )
    throw Error("Unsupported profile");
  const perShare = entry.mul(
    input.margin_profile === "MIS_20PCT_SIM" ? ".20" : "1",
  );
  const cap = capital.div(perShare).floor(),
    budget = capital.mul(pct).div(100);
  const fees = (q: Decimal) => leg(entry, q, long).plus(leg(stop, q, !long));
  let lo = new D(0),
    hi = D.min(cap.plus(1), budget.div(risk).floor());
  if (hi.gt(Number.MAX_SAFE_INTEGER))
    throw Error("Quantity exceeds supported range");
  while (lo.lt(hi)) {
    const mid = lo.plus(hi).plus(1).div(2).floor();
    if (mid.mul(risk).plus(fees(mid)).lte(budget)) lo = mid;
    else hi = mid.minus(1);
  }
  const q = D.min(cap, lo);
  return {
    qty: q.toNumber(),
    planned_loss_excl_fees: q.mul(risk).toFixed(2),
    estimated_round_trip_fee: fees(q).toFixed(2),
    required_capital: q.mul(perShare).toFixed(2),
    binding_constraint: lo.lte(cap) ? "RISK" : "CAPITAL",
    status: "OK",
  };
}
