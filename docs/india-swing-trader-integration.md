# India Swing Trader (`v0.1.1`) Integration

Integrated selectively from [`niftytrader36/india-swing-trader`](https://github.com/niftytrader36/india-swing-trader/releases/tag/v0.1.1) at pinned commit `8c9424809c52d60ae8cef52c4a5f1ed2bf499e64` (MIT License; verbatim copy in [third_party/india_swing_trader/LICENSE](../third_party/india_swing_trader/LICENSE)).

## Adopted (Typed, Sovereign-Native)

| Capability | Upstream Source | Project Implementation | Notes |
| --- | --- | --- | --- |
| Yahoo placeholder-bar stripping | `engine/data.py` (`is_placeholder`, `drop_placeholders`) | `core/data_hygiene.py` wired into `core/data_provider.py` | Removes flat zero-volume holiday/padding candles (`Volume == 0` and `O == H == L == C`) unless explicitly marked as exchange-filled. |
| Legacy + modern NSE bhavcopy gap repair | `engine/data.py` (`nse_eod`, `fill_missing_bars`) | `core/data_hygiene.py` + `scripts/repair_price_cache.py` | Adds pre-July-2024 CSV bhavcopy parsing (`SYMBOL/SERIES/.../PREVCLOSE`) alongside existing `core/market_capture.py` UDiFF parsing. Scales repaired rows via `prev_close_yahoo / PREVCLOSE_nse` and skips unscalable old gaps (>7 days apart). |
| NSE price-band tick-size rounding | `engine/card.py` (`tick_size`, `to_tick`) | `core/data_hygiene.py` (`nse_tick_size`, `round_to_nse_tick`) | Pure `Decimal` helper for the April 2025+ NSE price-band tick ladder without altering `core/swing.py` or `paper_policy_id`. |
| Advisory NSE filings & India news red-flag check | `engine/news.py` | `core/news_review.py` + `scripts/check_news.py` + `GET /api/news` / `POST /api/news/refresh` | Strictly advisory (`PASS` / `REVIEW`); never boosts scores or submits orders. Maps sector queries to Sovereign Engine's 12 sector keys. Includes `--asof` replay cutoff gating, XML DTD/entity rejection, RSS fallback, and atomic caching under `state/nse/`. |
| NSE ASM/GSM surveillance & board meetings | `engine/data.py` (`update_nse_extras`) | `core/news_review.py` | Best-effort fetcher into `state/nse/surveillance.json`. Missing, blocked, or stale snapshots stay fail-closed as `UNVERIFIED` (never treated as clear). |

## Intentionally Not Imported / Not Altered

- **`core/paper_ledger.py`, `core/trades.py`, `core/swing_replay.py`:** Retained verbatim; Sovereign Engine's append-only SQLite ledger, atomic fill/exit lifecycle, and reconciliation supersede upstream's flat JSON files (`engine/forward.py`, `engine/sim.py`).
- **`core/backtest.py` (`SWING_COST_MODEL`) & `core/swing.py`:** Left unchanged so historical comparison reports and `paper_policy_id` hashes (`_RULE_MODULES`) stay comparable. Delivery DP charges (`₹15.93`/sell scrip/day), revised NSE cash transaction fee (`0.00297%`), and `<1y` non-annualized return display should be adopted intentionally in a dedicated versioned strategy/cost change.
- **`core/market_capture.py`:** Retained strict UDiFF validation and SHA-256 `Observation` receipts untouched.
- **JSON Strategy Card DSL (`engine/expr.py`, `engine/card.py`) & static HTML dashboard (`engine/dashboard*.py`, `screener.py`):** Deferred/skipped to avoid maintaining a duplicate strategy runtime and UI alongside the React/FastAPI stack.
- **No unpinned downloads or broker execution:** Nothing installs from GitHub at runtime and no code places broker orders.

## Usage

```powershell
# Advisory news, NSE filings, and ASM/GSM surveillance review for latest scan picks
python scripts/check_news.py

# Explicit tickers or historical replay cutoff (no post-asof leakage)
python scripts/check_news.py --tickers RELIANCE.NS,TCS.NS --asof 2026-12-01T15:30:00+05:30

# Offline gap repair on a cached/saved price pickle using a local bhavcopy archive folder
python scripts/repair_price_cache.py --archive-dir PATH_TO_BHAVCOPY_ZIPS --dry-run
```

API endpoints (require `X-API-Key`):
- `GET /api/news` — returns cached advisory news & surveillance snapshot (`status: "UNAVAILABLE"` if never fetched; never performs blocking network I/O).
- `POST /api/news/refresh` — refreshes advisory review for explicit tickers (or latest scan picks) off the event loop, rate-limited at `2/minute`.
