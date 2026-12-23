CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS btree_gist;

CREATE TABLE users (
    user_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,               -- argon2id
    role VARCHAR(20) NOT NULL DEFAULT 'owner' CHECK (role IN ('owner', 'admin')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE instruments (
    instrument_id VARCHAR(32) PRIMARY KEY,     -- ISIN-anchored
    isin VARCHAR(20) UNIQUE NOT NULL,
    primary_symbol VARCHAR(24) NOT NULL,
    aliases_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    company_name VARCHAR(140) NOT NULL,
    sector VARCHAR(50) NOT NULL,               -- e.g. 'BANKING', 'IT'
    reference_index VARCHAR(32) NOT NULL,      -- e.g. 'NIFTY_BANK', 'NIFTY_IT'
    tick_size NUMERIC(10,4) NOT NULL CHECK (tick_size > 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE instrument_memberships (
    membership_id BIGSERIAL PRIMARY KEY,
    universe_version VARCHAR(32) NOT NULL,
    instrument_id VARCHAR(32) NOT NULL REFERENCES instruments(instrument_id),
    effective_from DATE NOT NULL,
    effective_to DATE,
    CHECK (effective_to IS NULL OR effective_to >= effective_from),
    EXCLUDE USING gist (
        universe_version WITH =,
        instrument_id WITH =,
        daterange(effective_from, COALESCE(effective_to, 'infinity'::date), '[]') WITH &&
    )
);

CREATE TABLE instrument_events (
    event_id BIGSERIAL PRIMARY KEY,
    instrument_id VARCHAR(32) NOT NULL REFERENCES instruments(instrument_id),
    trade_date_ist DATE NOT NULL,
    event_type VARCHAR(32) NOT NULL,
    known_at_utc TIMESTAMPTZ NOT NULL,
    blocks_strategy BOOLEAN NOT NULL DEFAULT TRUE,
    adj_factor NUMERIC(12,6) NOT NULL DEFAULT 1.000000
);
CREATE INDEX idx_inst_events_lookup ON instrument_events (instrument_id, trade_date_ist);

CREATE TABLE exchange_calendar (
    calendar_version VARCHAR(32) NOT NULL,
    trade_date_ist DATE NOT NULL,
    session_type VARCHAR(24) NOT NULL CHECK (session_type IN ('STANDARD', 'HOLIDAY', 'SPECIAL_UNSUPPORTED')),
    open_utc TIMESTAMPTZ,
    close_utc TIMESTAMPTZ,
    notes TEXT,
    PRIMARY KEY (calendar_version, trade_date_ist)
);

CREATE TABLE warmup_instrument_day (
    warmup_version VARCHAR(32) NOT NULL,
    trade_date_ist DATE NOT NULL,
    instrument_id VARCHAR(32) NOT NULL REFERENCES instruments(instrument_id),
    prior_close_adj NUMERIC(12,2) NOT NULL,
    seed_atr_14 NUMERIC(12,4) NOT NULL,
    seed_ema_9 NUMERIC(12,4),
    seed_ema_20 NUMERIC(12,4),
    PRIMARY KEY (warmup_version, trade_date_ist, instrument_id)
);

CREATE TABLE warmup_slot_volume (
    warmup_version VARCHAR(32) NOT NULL,
    trade_date_ist DATE NOT NULL,
    instrument_id VARCHAR(32) NOT NULL REFERENCES instruments(instrument_id),
    slot_end_ist VARCHAR(5) NOT NULL,          -- Bar END time in IST, e.g. '09:35'
    sample_count SMALLINT NOT NULL CHECK (sample_count >= 0),
    mean_vol_20 NUMERIC(16,4) NOT NULL,
    PRIMARY KEY (warmup_version, trade_date_ist, instrument_id, slot_end_ist)
);

CREATE TABLE runs (
    run_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id UUID NOT NULL REFERENCES users(user_id),
    deployment_mode VARCHAR(24) NOT NULL DEFAULT 'synthetic_replay'
        CHECK (deployment_mode IN ('synthetic_replay', 'historical_sim', 'live_monitored')),
    clock_mode VARCHAR(16) NOT NULL DEFAULT 'replay' CHECK (clock_mode IN ('replay', 'live')),
    trade_date_ist DATE NOT NULL,
    dataset_name VARCHAR(120) NOT NULL,
    dataset_hash VARCHAR(64) NOT NULL,
    calendar_version VARCHAR(32) NOT NULL,
    universe_version VARCHAR(32) NOT NULL,
    warmup_version VARCHAR(32) NOT NULL,
    strategy_version VARCHAR(32) NOT NULL,
    config_version VARCHAR(32) NOT NULL,
    fee_model_version VARCHAR(32) NOT NULL,
    fill_model_version VARCHAR(32) NOT NULL,
    required_instruments_json JSONB NOT NULL,
    broker_profile_json JSONB,
    config_json JSONB NOT NULL,
    pruned_through_seq BIGINT NOT NULL DEFAULT 0, -- Always 0 in Stage 1 (full retention)
    session_phase VARCHAR(32) NOT NULL DEFAULT 'PRE_OPEN',
    feed_health VARCHAR(24) NOT NULL DEFAULT 'REPLAY'
        CHECK (feed_health IN ('LIVE', 'STALE', 'DISCONNECTED', 'REPLAY')),
    last_data_ts_utc TIMESTAMPTZ,
    replay_state VARCHAR(16) NOT NULL DEFAULT 'PAUSED' CHECK (replay_state IN ('RUNNING', 'PAUSED', 'COMPLETED')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE index_observations (
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    index_id VARCHAR(32) NOT NULL,
    ts_utc TIMESTAMPTZ NOT NULL,
    ltp NUMERIC(12,2) NOT NULL,
    prior_close NUMERIC(12,2) NOT NULL,
    ret_pct NUMERIC(8,4) NOT NULL,
    is_complete BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY (run_id, index_id, ts_utc)
);

CREATE TABLE bars (
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    instrument_id VARCHAR(32) NOT NULL REFERENCES instruments(instrument_id),
    tf VARCHAR(8) NOT NULL CHECK (tf IN ('1m', '5m', '15m')),
    bar_start_utc TIMESTAMPTZ NOT NULL,
    bar_end_utc TIMESTAMPTZ NOT NULL,
    open NUMERIC(12,2),
    high NUMERIC(12,2),
    low NUMERIC(12,2),
    close NUMERIC(12,2),
    volume BIGINT NOT NULL DEFAULT 0,
    vwap NUMERIC(12,4),
    vwap_mode VARCHAR(16) NOT NULL DEFAULT 'trade_vwap' CHECK (vwap_mode IN ('trade_vwap', 'bar_approx')),
    is_complete BOOLEAN NOT NULL DEFAULT TRUE,
    has_gap BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (run_id, instrument_id, tf, bar_end_utc)
);

CREATE TABLE setups (
    setup_id UUID PRIMARY KEY,                 -- uuid5(APP_UUID_NAMESPACE, idempotency_key)
    run_id UUID NOT NULL REFERENCES runs(run_id),
    business_key VARCHAR(128) NOT NULL,
    idempotency_key VARCHAR(192) UNIQUE NOT NULL, -- run_id || '|' || business_key
    trade_date_ist DATE NOT NULL,
    instrument_id VARCHAR(32) NOT NULL REFERENCES instruments(instrument_id),
    symbol VARCHAR(24) NOT NULL,
    sector VARCHAR(50) NOT NULL,
    strategy_code VARCHAR(32) NOT NULL CHECK (strategy_code IN ('ORB_15', 'VWAP_PULLBACK', 'RS_LEADER')),
    strategy_version VARCHAR(32) NOT NULL,
    data_version VARCHAR(64) NOT NULL,
    bias VARCHAR(8) NOT NULL CHECK (bias IN ('LONG', 'SHORT')),
    entry_low NUMERIC(12,2) NOT NULL,
    entry_high NUMERIC(12,2) NOT NULL,
    worst_modeled_entry NUMERIC(12,2) NOT NULL,
    stop_loss NUMERIC(12,2) NOT NULL,
    modeled_stop_exit NUMERIC(12,2) NOT NULL,
    planned_modeled_risk_per_share NUMERIC(12,2) NOT NULL,
    target_1 NUMERIC(12,2) NOT NULL,
    target_2 NUMERIC(12,2) NOT NULL,
    planned_t1_rr NUMERIC(6,3) NOT NULL,
    simulated_qty INT NOT NULL CHECK (simulated_qty > 0),
    entry_deadline_utc TIMESTAMPTZ NOT NULL,
    effective_cutoff_utc TIMESTAMPTZ NOT NULL,
    cutoff_source VARCHAR(64) NOT NULL,
    rule_evidence_json JSONB NOT NULL,
    exchange_ts_utc TIMESTAMPTZ NOT NULL,
    decision_ts_utc TIMESTAMPTZ NOT NULL,
    UNIQUE (run_id, business_key),
    UNIQUE (run_id, trade_date_ist, instrument_id) -- Backstop only; CAP_INSTRUMENT checked in code under advisory lock
);
CREATE INDEX idx_setups_run ON setups (run_id, decision_ts_utc);

CREATE TABLE rule_rejections (
    rejection_id UUID PRIMARY KEY,             -- uuid5(APP_UUID_NAMESPACE, run_id || '|' || business_key)
    run_id UUID NOT NULL REFERENCES runs(run_id),
    business_key VARCHAR(160) NOT NULL,
    instrument_id VARCHAR(32) NOT NULL REFERENCES instruments(instrument_id),
    bar_end_utc TIMESTAMPTZ NOT NULL,
    strategy_code VARCHAR(32) NOT NULL,
    reason_code VARCHAR(40) NOT NULL CHECK (reason_code IN (
        'VWAP_GATE', 'INSUFFICIENT_RELVOL_SAMPLES', 'RELVOL_THRESHOLD',
        'MISSING_INDEX_OBSERVATION', 'STALE_INDEX_OBSERVATION', 'INDEX_GATE', 'REGIME_FILTER',
        'ENTRY_BAND_COLLAPSED', 'STOP_DIST_OUT_OF_BOUNDS', 'INSUFFICIENT_WORST_ENTRY_RR',
        'INVALID_PRICE_ORDER', 'CAP_SESSION', 'CAP_SECTOR', 'CAP_INSTRUMENT',
        'CORPORATE_EVENT_BLOCKED', 'FEED_GAP_SUPPRESSED'
    )),
    inputs_json JSONB NOT NULL,
    recorded_ts_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, business_key)
);
CREATE INDEX idx_rejections_run ON rule_rejections (run_id, bar_end_utc);

CREATE TABLE ledger_events (
    stream_seq BIGSERIAL PRIMARY KEY,
    event_id UUID UNIQUE NOT NULL,             -- uuid5(APP_UUID_NAMESPACE, idempotency_key)
    run_id UUID NOT NULL REFERENCES runs(run_id),
    business_key VARCHAR(160) NOT NULL,
    idempotency_key VARCHAR(224) UNIQUE NOT NULL, -- run_id || '|' || business_key
    setup_id UUID REFERENCES setups(setup_id),
    event_type VARCHAR(32) NOT NULL CHECK (event_type IN (
        'SETUP_PUBLISHED', 'FILL_RECORDED', 'SETUP_STATE_CHANGED', 'RULE_REJECTED',
        'LATE_TICK_DROPPED', 'LATE_BAR_FINAL_IGNORED', 'BATCH_INSTRUMENT_MISSING', 'SESSION_PHASE', 'FEED_HEALTH', 'RUN_CONTROL',
        'AUDIT_FINALIZED', 'OPERATOR_CORRECTION'
    )),
    exchange_ts_utc TIMESTAMPTZ NOT NULL,
    recorded_ts_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    payload_json JSONB NOT NULL,
    UNIQUE (run_id, business_key)
);
CREATE INDEX idx_ledger_run_seq ON ledger_events (run_id, stream_seq);

CREATE TABLE simulated_fills (
    fill_id UUID PRIMARY KEY,                  -- uuid5(APP_UUID_NAMESPACE, run_id || '|' || business_key)
    run_id UUID NOT NULL REFERENCES runs(run_id),
    business_key VARCHAR(160) NOT NULL,
    setup_id UUID NOT NULL REFERENCES setups(setup_id),
    stream_seq BIGINT NOT NULL REFERENCES ledger_events(stream_seq),
    leg_type VARCHAR(24) NOT NULL CHECK (leg_type IN (
        'ENTRY', 'TARGET_1', 'TARGET_2', 'STOP', 'ENTRY_STOP', 'TIME_EXIT', 'BROKER_CUTOFF_EXIT'
    )),
    observed_price NUMERIC(12,2) NOT NULL,
    fill_price NUMERIC(12,2) NOT NULL,
    slippage_bps NUMERIC(6,2) NOT NULL,
    qty INT NOT NULL CHECK (qty > 0),
    charged_fee NUMERIC(12,2) NOT NULL,
    fee_breakdown_json JSONB NOT NULL,
    fee_schedule_version VARCHAR(32) NOT NULL,
    is_bar_ambiguous BOOLEAN NOT NULL DEFAULT FALSE,
    exchange_ts_utc TIMESTAMPTZ NOT NULL,
    recorded_ts_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, business_key)
);
CREATE INDEX idx_fills_setup ON simulated_fills (setup_id, exchange_ts_utc);

CREATE TABLE setup_projections (
    setup_id UUID PRIMARY KEY REFERENCES setups(setup_id),
    run_id UUID NOT NULL REFERENCES runs(run_id),
    current_state VARCHAR(24) NOT NULL CHECK (current_state IN (
        'WAITING_ENTRY', 'OPEN', 'PARTIAL_T1', 'TARGET_COMPLETE',
        'STOPPED', 'ENTRY_STOP', 'TIME_EXIT', 'BROKER_CUTOFF_EXIT',
        'UNFILLED_EXPIRED', 'INVALIDATED', 'DATA_UNRESOLVED'
    )),
    invalidation_reason VARCHAR(32) CHECK (
        invalidation_reason IS NULL OR invalidation_reason IN ('STOP_BEFORE_ENTRY', 'TARGET_BEFORE_ENTRY', 'GAP_BEFORE_ENTRY')
    ),
    active_stop_loss NUMERIC(12,2) NOT NULL,
    actual_entry_fill NUMERIC(12,2),
    initial_risk_at_fill NUMERIC(14,2),
    fee_inclusive_initial_risk NUMERIC(14,2),
    remaining_qty INT NOT NULL,
    gross_pnl NUMERIC(14,2) NOT NULL DEFAULT 0.00,
    total_fees NUMERIC(14,2) NOT NULL DEFAULT 0.00,
    net_pnl NUMERIC(14,2) NOT NULL DEFAULT 0.00,
    realized_net_r NUMERIC(8,4),
    last_stream_seq BIGINT NOT NULL REFERENCES ledger_events(stream_seq),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE audit_summaries (
    summary_id UUID PRIMARY KEY,               -- uuid5(APP_UUID_NAMESPACE, run_id || '|audit_summary|rev:' || revision)
    run_id UUID NOT NULL REFERENCES runs(run_id),
    revision INT NOT NULL DEFAULT 1,
    published_count INT NOT NULL,
    entered_count INT NOT NULL,
    resolved_count INT NOT NULL,
    unfilled_count INT NOT NULL,
    invalidated_count INT NOT NULL,
    unresolved_count INT NOT NULL,
    zero_pnl_count INT NOT NULL,
    win_rate_pct NUMERIC(6,2),
    expectancy_r NUMERIC(8,4),
    gross_pnl_total NUMERIC(14,2) NOT NULL,
    fees_total NUMERIC(14,2) NOT NULL,
    net_pnl_total NUMERIC(14,2) NOT NULL,
    ambiguity_count INT NOT NULL DEFAULT 0,
    data_gap_notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, revision)
);

