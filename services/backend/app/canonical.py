"""The normalized public contract never serializes storage or transport identifiers."""

FIELDS = {
    "manifest": "deployment_mode trade_date_ist dataset_name dataset_hash calendar_version universe_version warmup_version strategy_version config_version fee_model_version fill_model_version required_instruments broker_profile",
    "setups": "business_key instrument_id symbol sector strategy_code bias entry_low entry_high worst_modeled_entry stop_loss modeled_stop_exit planned_modeled_risk_per_share target_1 target_2 planned_t1_rr simulated_qty entry_deadline_utc effective_cutoff_utc cutoff_source rule_evidence exchange_ts_utc decision_ts_utc current_state invalidation_reason active_stop_loss actual_entry_fill initial_risk_at_fill fee_inclusive_initial_risk remaining_qty gross_pnl total_fees net_pnl realized_net_r",
    "fills": "business_key setup_business_key ordinal leg_type observed_price fill_price slippage_bps qty charged_fee fee_breakdown fee_schedule_version is_bar_ambiguous exchange_ts_utc",
    "rejections": "business_key instrument_id bar_end_utc strategy_code reason_code inputs",
    "events": "ordinal business_key setup_business_key event_type exchange_ts_utc payload",
    "audit_summaries": "revision published_count entered_count resolved_count unfilled_count invalidated_count unresolved_count zero_pnl_count win_rate_pct expectancy_r gross_pnl_total fees_total net_pnl_total ambiguity_count data_gap_notes",
}


def select(section, row):
    return {k: row[k] for k in FIELDS[section].split()}


def export(r):
    result = {"manifest": select("manifest", r.manifest)}
    for section, rows, keys in [
        ("setups", r.sim.setups.values(), ["business_key"]),
        ("fills", r.sim.fills, ["ordinal", "business_key"]),
        ("rejections", r.rejections, ["business_key"]),
        (
            "events",
            [e for e in r.events if e["event_type"] not in ("FEED_HEALTH", "RUN_CONTROL")],
            ["ordinal", "business_key"],
        ),
        ("audit_summaries", r.sim.summaries, ["revision"]),
    ]:
        result[section] = [select(section, row) for row in sorted(rows, key=lambda x: tuple(x[k] for k in keys))]
    return result
