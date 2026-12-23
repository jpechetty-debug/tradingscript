"use client";
import { useState } from "react";
import { Setup } from "../lib/api";
import { sizing } from "../lib/sizing";
export default function Calculator({ s }: { s: Setup }) {
  const [capital, setCapital] = useState("100000.00"),
    [risk, setRisk] = useState("1.00"),
    [margin, setMargin] = useState("UNLEVERED_1X_SIM");
  let result;
  try {
    result = sizing({
      deployment_mode: "synthetic_replay",
      bias: s.bias,
      capital,
      risk_pct: risk,
      margin_profile: s.bias === "SHORT" ? margin : null,
      worst_modeled_entry: s.worst_modeled_entry,
      modeled_stop_exit: s.modeled_stop_exit,
      fee_schedule_version: "fee_schedule_test_v1",
    });
  } catch {}
  return (
    <section className="panel">
      <h2>Risk calculator</h2>
      <div className="inputs">
        <label>
          Capital · ₹
          <input
            inputMode="decimal"
            value={capital}
            onChange={(e) => setCapital(e.target.value)}
          />
        </label>
        <label>
          Risk · %
          <input
            inputMode="decimal"
            value={risk}
            onChange={(e) => setRisk(e.target.value)}
          />
        </label>
      </div>
      {s.bias === "SHORT" && (
        <label>
          Simulated margin
          <select value={margin} onChange={(e) => setMargin(e.target.value)}>
            <option value="UNLEVERED_1X_SIM">Unlevered · 1×</option>
            <option value="MIS_20PCT_SIM">20% margin</option>
          </select>
        </label>
      )}
      {result ? (
        <dl>
          <dt>Quantity</dt>
          <dd>{result.qty} shares</dd>
          <dt>Round-trip fees</dt>
          <dd>₹{result.estimated_round_trip_fee}</dd>
          <dt>Required capital</dt>
          <dd>₹{result.required_capital}</dd>
          <dt>Modeled loss before fees</dt>
          <dd>₹{result.planned_loss_excl_fees}</dd>
          <dt>Binding constraint</dt>
          <dd>{result.binding_constraint}</dd>
        </dl>
      ) : (
        <p>Enter valid capital and risk values.</p>
      )}
    </section>
  );
}
