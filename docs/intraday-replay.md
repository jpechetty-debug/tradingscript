# Nifty 50 intraday replay

The v3.2.6 PRD defines a private synthetic terminal first, followed by licensed historical evaluation and an entitled live rollout. The existing Sovereign scanner uses a Vite dashboard, SQLite, provider-backed scans and daily-bar research. The intraday terminal needs its own clock, tick-ordering rules and run-scoped immutable ledger. It shares the repository with the scanner and runs as a separate application.

## Run the terminal

From the repository root, run `docker compose up --build -d` and open [the local terminal](http://localhost:3000). Compose starts PostgreSQL 16, applies the Alembic migration, and starts FastAPI, Next.js and Caddy. Only the loopback proxy publishes a host port. Configure the replay variables in the root `.env` using the examples in `.env.example`. The first startup provisions the local owner using `LOCAL_OWNER_EMAIL` and `LOCAL_OWNER_PASSWORD`. The development defaults are `trader@local.dev` and `localdevpass`.

Choose **orb icicibank t1 entry stop**, select **Create run**, then **Resume**. The terminal shows the synthetic session clock, five-minute candles, published setups, rule inputs and fee-aware sizing. Open **Audit** to inspect each fill, see its itemized fees, review rule rejections and export the normalized JSON. Completed runs are available under **Previous runs**. Use `docker compose stop` to stop the stack and retain the database.

## Stage 1 implementation by milestone

| Milestone | Project change | Acceptance evidence |
| --- | --- | --- |
| 1. Private foundation | Separate web and backend services, shared fee and sizing contracts, local Caddy entry point and PostgreSQL schema. The runtime database role can append to the ledger and update projections. Cookie authentication uses Argon2id password hashes, trusted-proxy-aware login throttling and origin checks. | Startup, login, origin, rate limit and owner-isolation tests. |
| 2. Deterministic market data | JSONL input with versioned synthetic membership, calendar and warm-up. Five-minute batch closure uses a monotonic arrival clock with deadlines, half-open bars, trade VWAP, index timestamps, deduplication and gap handling. | Reordered ticks, missing and late finals, equality at the decision boundary, and quiet-session timer tests. |
| 3. Strategy and simulation | Full-precision Decimal ORB levels, ordered rejection reasons, ranked caps under a PostgreSQL advisory lock, long and short fills, cutoffs, fee-aware sizing and additive audit revisions. | 15 session inputs and 16 checked-in golden outputs. Odd-lot input runs at quantities 1 and 3. Python and TypeScript share five sizing vectors. |
| 4. Snapshots and recovery | Owner-scoped REST snapshots and exports, WebSocket notifications with a durable cursor, pause/resume and recoverable checkpoints. A transaction commits the input position, events, fills, projections and audit revision together. | Empty cursor, catch-up after disconnect, expired cursor, paused export and worker restart tests. |
| 5. Terminal | Next.js App Router, strict TypeScript, a split-pane chart, setup evidence, decimal.js sizing and session audit. The client refreshes the snapshot on durable events and applies price updates directly. | Type checks, Vitest, production build and browser checks at 1440 and 390 pixels. |
| 6. Reconciliation | Browser smoke through the same-origin proxy, with pause, reconnect, resume, chart and calculator checks. | The smoke compares UI net, gross and fees with PostgreSQL and compares exported bytes with the golden. |

### Fixture provenance and accounting

The PRD supplies example trades, exact rupee results, five sizing vectors and a scenario list. The complete synthetic event streams, one-day reference inputs and golden exports in this repository were constructed for those scenarios. Membership and calendar files cover the instruments and standard session used by the fixtures. They are synthetic test inputs for 20 November 2026. Full historical calendars, vendor prices and licensed constituent histories belong to Stage 2.

| Reference trade, 100 shares | Gross | Fees | Net | Realized net R |
| --- | ---: | ---: | ---: | ---: |
| ICICIBANK long | ₹662.50 | ₹103.35 | ₹559.15 | 0.7123 |
| INFY short | ₹832.50 | ₹108.29 | ₹724.21 | 0.7544 |

The same canonical export drives file comparisons and SHA-256 checks. It excludes physical database identifiers, replay controls and transient feed-health notifications. Tests make independent assertions about the reference economics, strict decision time, cap ordering, odd lots and audit revisions. Zero-setup sessions produce null win rate and expectancy.

## Reproduce the checks

Use Python 3.12 in a dedicated environment and Node.js 22 or newer. From the root:

```sh
python -m pip install -r services/backend/requirements-dev.txt
npm --prefix apps/web ci
python -m pytest services/backend/tests
npm --prefix apps/web test
npm --prefix apps/web run build
npm --prefix apps/web run typecheck
```

For the PostgreSQL integration tests, supply an empty disposable PostgreSQL 16 database with the bundled extensions available. Set `DATABASE_URL` to its migration owner connection, run `python -m services.backend.migrate`, and set `REPLAY_TEST_DATABASE_URL` to the migrated database. If `REPLAY_APP_DB_PASSWORD` is set during migration, the migrator provisions the restricted `replay_app` login and grants. Use that login for the tests. They create synthetic owners and runs in the test database. Without the test URL, pytest marks the database cases skipped.

With the stack running, install a browser with `python -m playwright install chromium`, then run `make replay-smoke` or `python -m services.backend.smoke`. The smoke reads PostgreSQL through Compose by default. For a native service stack, supply `REPLAY_TEST_DATABASE_URL`. Set `REPLAY_CHROME_PATH` to use an existing Chromium executable. The smoke creates one synthetic session using the configured local owner.

## Later release gates

| Stage | Work and evidence needed |
| --- | --- |
| 2. Historical evaluation | A licensed historical feed, point-in-time membership, session calendars, corporate events and warm-up coverage. Validate coverage and fills, version the historical fee model and report held-out results after costs. Specify and fixture-test VWAP_PULLBACK and RS_LEADER independently before enabling either. |
| 3. Live rollout | Written review of the actual outputs, signed rights for each delivery surface, server-side entitlements, and stale-feed, reconnect and recovery acceptance tests. |

The private service rejects historical or live deployment modes and external sharing at startup. The existing scanner has its own configuration and entry points.
