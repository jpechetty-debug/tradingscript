"""PostgreSQL persistence. One transaction publishes each checkpoint and all its ledger rows."""

import os
from uuid import UUID, uuid4, uuid5

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .canonical import FIELDS, select
from .money import fixed
from .provider import IST, stamp, utc

NAMESPACE = UUID(os.environ.get("APP_UUID_NAMESPACE", "9f8c2e14-4d3b-4c9a-9e21-7a6b5c4d3e2f"))
PROJECTION = FIELDS["setups"].split()[FIELDS["setups"].split().index("current_state") :]
SETUP = [k for k in FIELDS["setups"].split() if k not in PROJECTION and k != "rule_evidence"]


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row)


def uid(run, key):
    return uuid5(NAMESPACE, f"{run}|{key}")


def insert(db, table, data, suffix=""):
    columns = list(data)
    query = sql.SQL("INSERT INTO {} ({}) VALUES ({}) ").format(
        sql.Identifier(table),
        sql.SQL(",").join(map(sql.Identifier, columns)),
        sql.SQL(",").join(sql.Placeholder() for _ in columns),
    )
    values = [Jsonb(v) if isinstance(v, (list, dict)) else v for v in data.values()]
    return db.execute(query + sql.SQL(suffix), values)


def seed_tables(db, r):
    m = r.manifest
    insert(
        db,
        "exchange_calendar",
        dict(
            calendar_version=m["calendar_version"],
            trade_date_ist=r.day,
            session_type="STANDARD",
            open_utc=r.open,
            close_utc=r.close,
        ),
        "ON CONFLICT DO NOTHING",
    )
    for i, item in r.instruments.items():
        insert(
            db,
            "instruments",
            dict(
                instrument_id=i,
                isin=item["isin"],
                primary_symbol=item["symbol"],
                company_name=item["symbol"],
                sector=item["sector"],
                reference_index=item["reference_index"],
                tick_size=item["tick_size"],
            ),
            "ON CONFLICT DO NOTHING",
        )
        insert(
            db,
            "instrument_memberships",
            dict(
                instrument_id=i,
                universe_version=m["universe_version"],
                effective_from=item["effective_from"],
                effective_to=item["effective_to"],
            ),
            "ON CONFLICT DO NOTHING",
        )
        key = dict(warmup_version=m["warmup_version"], trade_date_ist=r.day, instrument_id=i)
        insert(
            db,
            "warmup_instrument_day",
            key | {k: r.seed[i][k] for k in ("prior_close_adj", "seed_atr_14", "seed_ema_9", "seed_ema_20")},
            "ON CONFLICT DO NOTHING",
        )
        for slot, value in r.seed[i]["slots"].items():
            insert(db, "warmup_slot_volume", key | dict(slot_end_ist=slot) | value, "ON CONFLICT DO NOTHING")


def new_run(db, owner, r):
    run = uuid4()
    seed_tables(db, r)
    manifest = dict(r.manifest)
    members, profile = manifest.pop("required_instruments"), manifest.pop("broker_profile")
    insert(
        db,
        "runs",
        manifest
        | dict(
            run_id=run,
            owner_id=owner,
            required_instruments_json=members,
            broker_profile_json=profile,
            config_json=dict(step=0, qty=r.qty, clock=stamp(r.open), prices={}),
        ),
    )
    return run


def lock(db, run):
    db.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (str(run),))


def control(db, run, row, state):
    config = dict(row["config_json"])
    n = config.get("control_seq", 0) + 1
    config["control_seq"] = n
    key = f"ctrl:{n}"
    insert(
        db,
        "ledger_events",
        dict(
            run_id=run,
            event_id=uid(run, key),
            business_key=key,
            idempotency_key=f"{run}|{key}",
            event_type="RUN_CONTROL",
            exchange_ts_utc=config["clock"],
            payload_json={"replay_state": state},
        ),
    )
    db.execute("UPDATE runs SET replay_state=%s,config_json=%s WHERE run_id=%s", (state, Jsonb(config), run))


def checkpoint(db, run, r, old, config, step, done):
    """Called with the run advisory lock held, including the preceding engine steps and cap checks."""
    bars, indices, events, rejections, fills, audits = old
    for b in r.bars[bars:]:
        insert(db, "bars", {"run_id": run} | b)
    for idx in r.indices[indices:]:
        insert(
            db,
            "index_observations",
            dict(
                run_id=run,
                index_id=idx["index_id"],
                ts_utc=idx["ts"],
                ltp=idx["ltp"],
                prior_close=idx["prior_close"],
                ret_pct=fixed(idx["ret"], 4),
                is_complete=idx["is_complete"],
            ),
            "ON CONFLICT DO NOTHING",
        )
    seqs, changed = {}, {}
    by_key = {s["business_key"]: s for s in r.sim.setups.values()}
    for e in r.events[events:]:
        key, bk = e["business_key"], e["setup_business_key"]
        sid = uid(run, bk) if bk else None
        if e["event_type"] == "SETUP_PUBLISHED":
            s = by_key[bk]
            insert(
                db,
                "setups",
                {k: s[k] for k in SETUP}
                | dict(
                    setup_id=sid,
                    run_id=run,
                    trade_date_ist=r.day,
                    strategy_version=r.manifest["strategy_version"],
                    data_version=r.manifest["dataset_hash"],
                    rule_evidence_json=s["rule_evidence"],
                    idempotency_key=f"{run}|{bk}",
                ),
            )
        seq = insert(
            db,
            "ledger_events",
            dict(
                run_id=run,
                event_id=uid(run, key),
                business_key=key,
                idempotency_key=f"{run}|{key}",
                setup_id=sid,
                event_type=e["event_type"],
                exchange_ts_utc=e["exchange_ts_utc"],
                payload_json=e["payload"],
            ),
            "RETURNING stream_seq",
        ).fetchone()["stream_seq"]
        seqs[key] = seq
        if bk:
            changed[bk] = seq
    for bk, seq in changed.items():
        data = {k: by_key[bk][k] for k in PROJECTION} | dict(run_id=run, setup_id=uid(run, bk), last_stream_seq=seq)
        update = ",".join(f"{k}=EXCLUDED.{k}" for k in [*PROJECTION, "last_stream_seq"])
        insert(db, "setup_projections", data, f"ON CONFLICT (setup_id) DO UPDATE SET {update}, updated_at=now()")
    for row in r.rejections[rejections:]:
        data = dict(row)
        data["inputs_json"] = data.pop("inputs")
        insert(db, "rule_rejections", data | dict(run_id=run, rejection_id=uid(run, data["business_key"])))
    for row in r.sim.fills[fills:]:
        data = dict(row)
        key = data["business_key"]
        data.pop("ordinal")
        data["fee_breakdown_json"] = data.pop("fee_breakdown")
        data["setup_id"] = uid(run, data.pop("setup_business_key"))
        insert(db, "simulated_fills", data | dict(run_id=run, fill_id=uid(run, key), stream_seq=seqs[key]))
    for a in r.sim.summaries[audits:]:
        insert(db, "audit_summaries", a | dict(run_id=run, summary_id=uid(run, f"audit_summary|rev:{a['revision']}")))
    vwaps = {
        i: fixed(r.builder.turnover[i, "5m"] / volume, 4)
        for (i, tf), volume in r.builder.volume.items()
        if tf == "5m" and volume
    }
    cfg = config | dict(
        step=step,
        clock=stamp(r.clock.now),
        prices=r.prices,
        vwaps=vwaps,
        price_times={i: stamp(ts) for i, ts in r.last_trade.items()},
    )
    db.execute(
        """UPDATE runs SET config_json=%s, session_phase=%s,feed_health=%s,last_data_ts_utc=%s,replay_state=%s
                  WHERE run_id=%s""",
        (Jsonb(cfg), r.phase, r.health, r.last_data, "COMPLETED" if done else "RUNNING", run),
    )
    if done:
        control(db, run, {"config_json": cfg}, "COMPLETED")


def counts(r):
    return tuple(map(len, (r.bars, r.indices, r.events, r.rejections, r.sim.fills, r.sim.summaries)))


def clean(row):
    from datetime import datetime, date
    from decimal import Decimal

    return {
        k: (stamp(v) if isinstance(v, datetime) else str(v) if isinstance(v, (UUID, Decimal, date)) else v)
        for k, v in row.items()
    }


def snapshot(db, row):
    run = row["run_id"]

    def rows(query):
        return [clean(x) for x in db.execute(query, (run,))]

    setups = rows("""SELECT s.*,p.*,s.rule_evidence_json AS rule_evidence FROM setups s JOIN setup_projections p
                     USING(setup_id,run_id) WHERE s.run_id=%s ORDER BY s.business_key""")
    for s in setups:
        s.update(effective_cutoff_ist=utc(s["effective_cutoff_utc"]).astimezone(IST).isoformat())
    audits = rows("SELECT * FROM audit_summaries WHERE run_id=%s ORDER BY revision")
    rejections = rows("SELECT *,inputs_json AS inputs FROM rule_rejections WHERE run_id=%s ORDER BY business_key")
    events = rows("""SELECT e.*,s.business_key AS setup_business_key,e.payload_json AS payload FROM ledger_events e
                     LEFT JOIN setups s USING(setup_id) WHERE e.run_id=%s ORDER BY e.stream_seq""")
    cursor = events[-1]["stream_seq"] if events else 0
    durable = [e for e in events if e["event_type"] not in ("RUN_CONTROL", "FEED_HEALTH")]
    ordinals = {}
    for n, e in enumerate(durable, 1):
        e["ordinal"] = ordinals[e["stream_seq"]] = n
    fills = rows("""SELECT f.*,s.business_key AS setup_business_key,f.fee_breakdown_json AS fee_breakdown
                    FROM simulated_fills f JOIN setups s USING(setup_id) WHERE f.run_id=%s ORDER BY f.stream_seq""")
    for f in fills:
        f["ordinal"] = ordinals[f["stream_seq"]]
    m = clean(row) | dict(
        required_instruments=row["required_instruments_json"], broker_profile=row["broker_profile_json"]
    )
    canonical = {"manifest": select("manifest", m)}
    for section, values in (
        ("setups", setups),
        ("fills", fills),
        ("events", durable),
        ("audit_summaries", audits),
        ("rejections", rejections),
    ):
        canonical[section] = [select(section, v) for v in values]
    index = rows(
        "SELECT ltp,ret_pct FROM index_observations WHERE run_id=%s AND index_id='NIFTY_50' AND is_complete ORDER BY ts_utc DESC LIMIT 1"
    )
    cfg = row["config_json"]
    return dict(
        run_id=str(run),
        **canonical["manifest"],
        replay_state=row["replay_state"],
        session_phase=row["session_phase"],
        feed_health=row["feed_health"],
        clock_ist=utc(cfg["clock"]).astimezone(IST).isoformat(),
        last_data_ts_ist=row["last_data_ts_utc"].astimezone(IST).isoformat() if row["last_data_ts_utc"] else None,
        nifty50=index[0] if index else None,
        stream_cursor=cursor,
        prices=cfg["prices"],
        canonical=canonical,
        setups=[
            select("setups", s) | {"setup_id": s["setup_id"], "effective_cutoff_ist": s["effective_cutoff_ist"]}
            for s in setups
        ],
        bars=rows(
            "SELECT instrument_id,tf,bar_end_utc,open,high,low,close,volume,vwap FROM bars WHERE run_id=%s AND is_complete ORDER BY bar_end_utc,instrument_id"
        ),
    )
