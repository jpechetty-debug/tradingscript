"use client";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, ApiError, clock, human, Snapshot } from "../lib/api";
import { useReplay } from "../lib/useReplay";
import Chart from "./Chart";
import Calculator from "./Calculator";

type Directory = {
  datasets: string[];
  runs: { run_id: string; dataset_name: string; replay_state: string }[];
};
function AuditView({ s }: { s: Snapshot }) {
  const [tab, setTab] = useState("ledger");
  const a = s.canonical.audit_summaries.at(-1);
  return (
    <>
      <section className="panel">
        <div className="row">
          <h2>Session audit</h2>
          <a href={`/api/v1/runs/${s.run_id}/export`} download>
            Export JSON ↓
          </a>
        </div>
        {a ? (
          <>
            <div className="metrics">
              <div>
                <small>
                  {a.unresolved_count ? "Partial realized net" : "Net P&L"}
                </small>
                <strong data-testid="net">₹{a.net_pnl_total}</strong>
              </div>
              <div>
                <small>Gross P&L</small>
                <strong>₹{a.gross_pnl_total}</strong>
              </div>
              <div>
                <small>Fees</small>
                <strong>₹{a.fees_total}</strong>
              </div>
              <div>
                <small>Resolved</small>
                <strong>
                  {a.resolved_count} / {a.published_count}
                </strong>
              </div>
              <div>
                <small>Expectancy</small>
                <strong>{a.expectancy_r ?? "—"} R</strong>
              </div>
            </div>
            <small>
              Revision {a.revision} · {a.unresolved_count} unresolved · win rate{" "}
              {a.win_rate_pct ?? "—"}%
            </small>
          </>
        ) : (
          <p>Reconciliation runs at session close.</p>
        )}
      </section>
      <section className="panel">
        <div className="tabs">
          {["ledger", "rejections"].map((k) => (
            <button key={k} aria-pressed={tab === k} onClick={() => setTab(k)}>
              {k}
            </button>
          ))}
        </div>
        {tab === "ledger" ? (
          s.canonical.events.map((e) => {
            const fill = s.canonical.fills.find(
              (f) => f.business_key === e.business_key,
            );
            return (
              <div className="event" key={e.business_key}>
                <time>{clock(e.exchange_ts_utc)}</time>
                <span>{human(e.event_type)}</span>
                {fill ? (
                  <details>
                    <summary>
                      {human(fill.leg_type)} · {fill.qty} shares at ₹
                      {fill.fill_price}
                    </summary>
                    <dl>
                      {Object.entries(fill.fee_breakdown).map(([k, v]) => (
                        <div key={k}>
                          <dt>{human(k)}</dt>
                          <dd>₹{v}</dd>
                        </div>
                      ))}
                    </dl>
                  </details>
                ) : (
                  <details>
                    <summary>{e.business_key}</summary>
                    <small>{JSON.stringify(e.payload)}</small>
                  </details>
                )}
              </div>
            );
          })
        ) : s.canonical.rejections.length ? (
          s.canonical.rejections.map((r) => (
            <div className="event" key={r.business_key}>
              <time>{clock(r.bar_end_utc)}</time>
              {human(r.reason_code)}
              <small>{r.instrument_id}</small>
            </div>
          ))
        ) : (
          <p>No rule rejections in this run.</p>
        )}
      </section>
    </>
  );
}

export default function Terminal({ audit }: { audit: boolean }) {
  const [dir, setDir] = useState<Directory | null>(null),
    [auth, setAuth] = useState(false),
    [msg, setMsg] = useState(""),
    [busy, setBusy] = useState(false);
  const [dataset, setDataset] = useState("orb_icicibank_t1_entry_stop"),
    [run, setRun] = useState(""),
    [pick, setPick] = useState("");
  const { snapshot: s, error } = useReplay(run);
  const reload = useCallback(async () => {
    try {
      const d = await api<Directory>("runs");
      setDir(d);
      setAuth(false);
      const saved = sessionStorage.getItem("replay-run");
      setRun(
        d.runs.find((r) => r.run_id === saved)?.run_id ??
          d.runs[0]?.run_id ??
          "",
      );
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) {
        setAuth(true);
        setDir(null);
        setRun("");
      } else throw e;
    }
  }, []);
  useEffect(() => {
    void reload().catch((e) => setMsg(String(e)));
  }, [reload]);
  const perform = async (f: () => Promise<void>) => {
    setBusy(true);
    setMsg("");
    try {
      await f();
    } catch (e) {
      setMsg(String(e));
    } finally {
      setBusy(false);
    }
  };
  function choose(id: string) {
    setRun(id);
    setPick("");
    sessionStorage.setItem("replay-run", id);
  }
  const selected =
    s?.setups.find((x) => x.instrument_id === pick) ?? s?.setups[0];
  const symbol = selected?.instrument_id ?? s?.required_instruments[0];
  const bars = useMemo(
    () =>
      s?.bars.filter((b) => b.instrument_id === symbol && b.tf === "5m") ?? [],
    [s?.bars, symbol],
  );
  return (
    <main>
      <header>
        <div className="brand">
          <i aria-hidden />
          Nifty 50 <span>/</span> Replay
        </div>
        {dir && (
          <nav>
            <Link aria-current={!audit ? "page" : undefined} href="/">
              Terminal
            </Link>
            <Link aria-current={audit ? "page" : undefined} href="/audit">
              Audit
            </Link>
            <button
              disabled={busy}
              onClick={() =>
                perform(async () => {
                  await api("auth/logout", {});
                  await reload();
                })
              }
            >
              Sign out
            </button>
          </nav>
        )}
      </header>
      {(msg || error) && <p role="alert">{msg || error}</p>}
      {auth ? (
        <form
          className="panel login"
          onSubmit={(e) => {
            e.preventDefault();
            const data = new FormData(e.currentTarget);
            void perform(async () => {
              await api("auth/login", Object.fromEntries(data));
              await reload();
            });
          }}
        >
          <small>Private synthetic replay</small>
          <h1>Sign in</h1>
          <label>
            Email
            <input name="email" type="email" required autoComplete="username" />
          </label>
          <label>
            Password
            <input
              name="password"
              type="password"
              required
              autoComplete="current-password"
            />
          </label>
          <button className="primary" disabled={busy}>
            Sign in
          </button>
        </form>
      ) : !dir ? (
        <p>Loading terminal…</p>
      ) : (
        <>
          <div className="title">
            <div>
              <small>Private workspace · synthetic replay</small>
              <h1>{audit ? "Session audit" : "Replay terminal"}</h1>
            </div>
            <label>
              Previous runs
              <select
                aria-label="Previous runs"
                value={run}
                onChange={(e) => choose(e.target.value)}
              >
                <option value="">Select run</option>
                {dir.runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {human(r.dataset_name)} · {r.run_id.slice(0, 6)}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="controls">
            <label>
              Synthetic session
              <select
                value={dataset}
                onChange={(e) => setDataset(e.target.value)}
              >
                {dir.datasets.map((k) => (
                  <option value={k} key={k}>
                    {human(k)}
                  </option>
                ))}
              </select>
            </label>
            <button
              className="primary"
              disabled={busy}
              onClick={() =>
                perform(async () => {
                  const r = await api<{ run_id: string }>("runs", {
                    dataset_name: dataset,
                  });
                  await reload();
                  choose(r.run_id);
                })
              }
            >
              Create run
            </button>
            {s && s.replay_state !== "COMPLETED" && (
              <button
                disabled={busy}
                onClick={() =>
                  perform(async () => {
                    await api(
                      `runs/${run}/control/${s.replay_state === "RUNNING" ? "pause" : "resume"}`,
                      {},
                    );
                  })
                }
              >
                {s.replay_state === "RUNNING" ? "Pause" : "Resume"}
              </button>
            )}
          </div>
          {s ? (
            <>
              <div className="status">
                <span>{human(s.dataset_name)} · synthetic</span>
                <b>{human(s.replay_state)}</b>
                <span>
                  {s.trade_date_ist} · {clock(s.clock_ist)} IST
                </span>
                <span>{human(s.session_phase)}</span>
                <span>Feed · {s.feed_health}</span>
                <span>Nifty 50 · {s.nifty50?.ltp ?? "—"}</span>
              </div>
              {audit ? (
                <AuditView s={s} />
              ) : (
                <div className="split">
                  <aside className="panel">
                    <div className="row">
                      <h2>Setups</h2>
                      <small>{s.setups.length} / 5</small>
                    </div>
                    {s.setups.length ? (
                      s.setups.map((x) => (
                        <button
                          className="setup"
                          aria-pressed={x === selected}
                          onClick={() => setPick(x.instrument_id)}
                          key={x.setup_id}
                        >
                          <b>{x.symbol}</b>
                          <span>{x.bias} · ORB 15</span>
                          <small>{human(x.current_state)}</small>
                        </button>
                      ))
                    ) : (
                      <p>
                        {s.replay_state === "COMPLETED"
                          ? "No setups qualified this session."
                          : "Waiting for a qualifying breakout."}
                      </p>
                    )}
                  </aside>
                  <div>
                    <section className="panel">
                      <div className="row">
                        <h2>
                          {selected?.symbol ?? symbol} <small>5 min</small>
                        </h2>
                        <b>{symbol ? s.prices[symbol] : "—"}</b>
                      </div>
                      <Chart bars={bars} />
                    </section>
                    {selected && (
                      <div className="details">
                        <section className="panel">
                          <h2>Rule evidence</h2>
                          <dl>
                            {Object.entries({
                              ...selected.rule_evidence,
                              entry_band:
                                selected.entry_low +
                                " – " +
                                selected.entry_high,
                              stop: selected.stop_loss,
                              target_1: selected.target_1,
                              target_2: selected.target_2,
                            }).map(([k, v]) => (
                              <div key={k}>
                                <dt>{human(k)}</dt>
                                <dd>{v ?? "—"}</dd>
                              </div>
                            ))}
                          </dl>
                        </section>
                        <Calculator s={selected} />
                      </div>
                    )}
                  </div>
                </div>
              )}
            </>
          ) : (
            <p>
              {run
                ? "Loading replay…"
                : "Create a run to inspect a synthetic session."}
            </p>
          )}
        </>
      )}
    </main>
  );
}
