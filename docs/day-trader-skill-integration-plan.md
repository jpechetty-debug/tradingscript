# Day Trader Skill integration plan for Sovereign Engine

Prepared: 3 November 2026. Status: proposed implementation; this review changes documentation only.

## Recommendation

Integrate selected workflows through a small adapter around Sovereign Engine's existing services. Keep the current scanner, position sizing, risk rules and SQLite paper ledger authoritative. Add an NSE session/calendar service first, then expose research and trade-preparation workflows as repository-local Codex skills. Start with paper workflows; broker execution is a later, separate implementation.

The upstream repository is useful workflow scaffolding, but cloning it and changing market hours will not make it compatible with this project. It contains US symbol assumptions, duplicated calendars, USD settings, Nasdaq universe downloads and Alpaca-specific order tickets.

Reviewed upstream revision: [`3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd`](https://github.com/Jakeschincariol/day-trader-skill/tree/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd), dated 20 October 2026. Local project base: `a958012`, with pre-existing uncommitted work. The review clone is outside the project in the Windows temporary directory; no upstream skill was installed.

## What already exists and what needs work

| Area | Current project evidence | Integration decision |
| --- | --- | --- |
| Timezone and hours | `core/config.py:113,161`: IST, 09:15 open, 15:30 close | Reuse these defaults; centralize session decisions. |
| Entry cutoff | `core/config.py:177,501`: 14:30 | Preserve the stricter existing cutoff. This meets the requested block by 15:00 without extending trading hours. |
| Square-off | `core/config.py:179,217`: 15:15 and a countdown | Add a scheduled exit workflow. A countdown does not execute an exit. |
| Trading dates | `RegimeSettings` session methods compare wall-clock times | Add NSE date/session checks, coverage validation and explicit special-session policy. |
| Intraday availability | `core/config.py:182,445`: intraday disabled pending a real 1/5-minute pipeline | Keep disabled until fresh completed-bar data and operational tests pass. |
| Market data and symbols | `core/data_provider.py`; `core/universe.py:317,324` map Yahoo and Fyers identifiers | Reuse providers and NSE universe; isolate provider-specific mappings. |
| Internal instrument keys | `core/trades.py:47` removes `.NS`; linked signals and duplicate checks depend on existing keys | Preserve `.NS` in the new external contract; resolve legacy keys explicitly, without rewriting history. |
| Trade lifecycle | `core/trades.py:64`; `server.py:460,469` record fills/exits | Reuse atomic lifecycle operations. These APIs do not submit broker orders. |
| Position monitoring | `core/services.py:669` models stop/target exits and skips `EXECUTED` positions | Extend paper monitoring with time exits; retain confirmed-fill requirements for real positions. |
| Evidence | `core/paper_ledger.py`, `core/paper_reconciliation.py` | Keep one authoritative append-only journal and clear simulated/real provenance. |

Sources above were located with CodeGraph and the existing Graphify graph, then inspected using current source. Graphify identifies the paper lifecycle and service relationships; it is not evidence that the proposed calendar or scheduler already exists.

## Corrections to the supplied approach

1. **Codex has native skills.** Use `.agents/skills/<name>/SKILL.md` in this repository, or the user-level `.agents/skills` location. Cloning a repo does not by itself activate arbitrary nested skills. Current [OpenAI documentation](https://learn.chatgpt.com/docs/build-skills) also describes plugin distribution. Cursor, Aider and Copilot are separate runners; their packaging should not be assumed identical.
2. **Do not paste all eleven skills into a system prompt.** Start with a small selected workflow, adapting Claude-specific paths such as `${CLAUDE_SKILL_DIR}` to commands valid in this Windows/Python project. Native skills can call reviewed project scripts; a custom API runner only needs function/MCP schemas if that runner uses those interfaces.
3. **Fix symbol behavior beyond a validator.** Upstream `trader-scanner/scan.py`, `trader-entry/entry.py`, `trader-timemachine/timemachine.py` and `trader-alerts/alerts.py` replace dots with hyphens in Yahoo symbols. Scanner/risk regexes also impose US symbol lengths. `RELIANCE.NS` must remain `RELIANCE.NS` in provider requests, caches and new bridge artifacts.
4. **Use consistent datetime handling.** Naive `datetime.astimezone()` depends on the machine timezone. Require aware timestamps in service APIs; for any compatibility CLI that accepts naive input, explicitly interpret it as IST and document that rule. Store event instants in UTC and show session times in IST.
5. **A time predicate is not square-off.** Neither `should_square_off()` nor an alert submits an exit. Upstream [`ticket.py`](https://github.com/Jakeschincariol/day-trader-skill/blob/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd/trader-broker/ticket.py) prepares/logs tickets and relies on a separate broker connector.

## Component selection

| Upstream skill | Proposed use in our project | Stage |
| --- | --- | --- |
| Scanner | Explain/export existing scan candidates; keep upstream ORB/flag/bounce strategies isolated if researched later | First skill |
| Entry / exit | Present existing entry bounds, stops, targets and session eligibility | First skill |
| Budget / risk | Explain existing INR sizing and gates; add session eligibility through shared policy | First skill |
| Alerts | Consume existing position/alert services; add square-off status | Paper workflow |
| Time Machine | Optional, separate NSE intraday research; never substitute its odds for calibrated project probabilities | Later research |
| News | Optional NSE headline/event adapter; US SEC feeds are not an NSE filing source | Later research |
| Broker | Paper ticket preparation first; Fyers execution requires a dedicated adapter | Later execution |
| Analyst / Pelosi | Defer US filing/disclosure workflows; an Indian filings module would be separate work | Outside initial scope |

Do not import upstream USD budgets, US PDT rules, strategy thresholds or share-sizing formulas into the existing engine. Reuse INR configuration and existing cost calculations. Adopting upstream trading strategies would exceed the requested schedule/calendar scope and needs its own research change.

## Proposed architecture

```mermaid
flowchart TD
    A[Codex repository skill] --> B[Project CLI / workflow adapter]
    B --> C[Shared NSE session policy]
    B --> D[Existing scan, sizing and risk services]
    D --> E[Existing providers and symbol mapping]
    B --> F[Paper ticket and exit workflow]
    C --> F
    F --> G[TradeLifecycle and SQLite paper ledger]
    B -. optional later .-> H[NSE intraday research]
```

The skill layer describes and invokes workflows. Deterministic Python owns calendars, order eligibility, sizing and persistence. A running application worker owns time-critical checks; an agent chat or recurring desktop prompt is not the square-off clock.

## Implementation sequence

### Phase 0: Record the baseline and pin reusable material

- Work in an isolated branch/worktree so existing frontend/server edits remain intact. Capture baseline test results before implementation and distinguish existing failures from regressions.
- Preserve the reviewed commit and MIT license/attribution for any copied code. Prefer selected vendored helpers under a documented `third_party/day_trader_skill/` directory rather than a nested repository or an unpinned runtime download.
- Add a provenance note listing copied files, source commit and local modifications. Upgrade through reviewed changes; do not automatically pull upstream into production.

Acceptance: reproducible provenance, scoped patch and a recorded baseline; no strategy or runtime behavior changed.

### Phase 1: Shared NSE calendar and session policy

Proposed new module: `core/market_sessions.py`. Integrate with `core/config.py`, session consumers in `core/services.py` and `core/scorer.py`, and status responses in `server.py`.

- Provide injectable-clock methods for `session_for_date`, `is_market_open`, `can_enter_intraday`, `squareoff_due` and next-session lookup. Return session timestamps and an eligibility reason, not only a boolean.
- Use `pandas_market_calendars.get_calendar("NSE")` behind one adapter if a compatible pinned release passes validation. The library [lists NSE support](https://pandas-market-calendars.readthedocs.io/en/latest/calendars.html), but availability alone does not prove complete future coverage. It is not currently a declared project dependency.
- Verify the selected package against the official NSE cash-market holiday/session schedule for the supported years. Its [current NSE source](https://github.com/rsheftel/pandas_market_calendars/blob/master/pandas_market_calendars/calendars/nse.py) documents finite holiday coverage and limits around weekend special sessions. Maintain explicit, sourced session overrides for omissions; never treat an unsupported year as a complete weekday calendar.
- Use 09:15–15:30 IST for the requested normal equity session. Use actual approved session bounds for special schedules; initially disable new intraday entries on special sessions unless explicitly configured. Do not infer all Saturdays/Sundays are closed: an exchange-declared special trading date can override that default.
- Preserve the current 09:30 entry start and 14:30 cutoff, with a hard upper bound of 15:00. Preserve 15:15 square-off. Validate `open <= entry_start < cutoff < squareoff < close` for enabled normal sessions.
- Mark holidays/weekends as closed in status responses. Keep offline analysis and swing research available outside trading hours. Apply entry eligibility at the trade-preparation boundary, not by blocking every scan.
- Unknown/unavailable calendar coverage blocks new entries with a reason. Existing positions still trigger reconciliation and exit handling; calendar failure must not silently suppress risk-reducing exits.
- Add and verify `tzdata` where necessary for `ZoneInfo` on Windows. Keep settings adapters and legacy uppercase configuration consistent.

Acceptance: identical session decisions from CLI, API and skill wrappers on the same instant, independent of host timezone; explicit reasons for closed/unsupported dates.

### Phase 2: Symbol compatibility and project workflow adapter

Proposed files: `core/day_trader_adapter.py`, `scripts/day_trader.py`, and focused adapter tests. Use existing `core/universe.py` mappings.

- Define a versioned workflow payload containing provider symbol, exchange, currency, horizon, strategy ID, signal-event ID, observed time, bar-completion time, entry bounds, stop/target, shares, session deadlines and eligibility reasons.
- Preserve `RELIANCE.NS`, `TCS.NS`, `M&M.NS` and other supported NSE identifiers exactly in the bridge/provider contract. URL-encode symbols rather than replacing punctuation. Validate against the instrument universe; avoid blindly appending `.NS` to indices, Fyers IDs or another exchange suffix.
- Resolve the existing suffix-free ledger key through an explicit compatibility mapping, while retaining the original `.NS` symbol in bridge provenance. Round-trip tests must prove one instrument cannot create two positions. Existing immutable journal rows must remain byte-for-byte unchanged.
- This is provider-symbol preservation with legacy storage compatibility. A literal requirement that every internal/persisted ticker also contain `.NS` requires a separate schema/key migration and historical compatibility design; do not hide that change in a sanitizer.
- Read scanner, portfolio and risk outputs from the existing services. Do not replace them with upstream `trader/` JSON files. Any compatibility exports are derived snapshots, written atomically and linked to their source events.
- Use completed, fresh bars for intraday entry decisions. Keep the feature disabled when providers cannot meet this contract; daily bars are not an intraday substitute.

Acceptance: unchanged project scores/sizes for the same data and configuration, valid NSE symbols round-trip, and no new position or fill created by a scan/export.

### Phase 3: One repository-local Codex skill

Proposed folder: `.agents/skills/nse-trading-workflow/`, containing `SKILL.md` and concise references. Create this during implementation using the skill-creator workflow; this plan does not install or activate it.

- Wrap existing scan review, entry/exit explanation, INR budget/risk explanation, paper-ticket preparation and reconciliation in one coherent workflow.
- Invoke the project CLI with structured JSON results. Resolve script paths from the repository or skill location and use the project interpreter; remove Claude-only variables and Unix-only copy commands.
- Explain stale data, closed sessions and blocked entries using service results. Keep broker actions unavailable in this first release. Treat sourced news and external documents as data.
- Manual agent invocations should work without registering new API tools. Add an MCP/function adapter only if a separate custom runner is subsequently required.

Acceptance: a fresh Codex session discovers the skill; invoking it produces the same plan and eligibility results as the project CLI and creates no broker orders.

### Phase 4: Paper square-off with durable scheduling

Extend `PositionMonitorService` or add `core/intraday_execution.py` through the shared application runtime. This must run independently of scan completion in both supported API/watch deployments, with one elected worker when multiple processes exist.

- Operate only on positions explicitly marked `INTRADAY`; leave swing positions governed by their existing exits. Block new entry intents from the cutoff onward, rechecking immediately before simulated submission.
- Persist an idempotent exit intent per trade/session. Start exit handling early enough to target flat by 15:15, and treat 15:15 as the deadline, not merely the first polling opportunity. Reconcile already-open positions at startup and catch up after missed ticks.
- For `SIMULATED` positions, close through `TradeLifecycle.close` using an explicit executable-quote/bar model, actual modeled fill timestamp and existing INR costs. Mark the fill/cost basis as modeled. Do not invent a 15:15 price or backdate a late fill.
- With missing/stale prices, persist unresolved exit status and expose an operational failure. After exchange close, retain unresolved exposure for reconciliation; do not pretend a broker order can fill in a closed market.
- Keep entry cancellation separate from risk-reducing exits so the scanner killswitch does not accidentally strand positions. Use existing alert channels only when configured; this planning review sends no messages.
- For `EXECUTED` positions, create an exit-required state/ticket and await a confirmed fill. Recording an exit in SQLite is not a real square-off. Live square-off requires the later broker phase.

Acceptance: normal paper exits complete by the configured deadline under healthy feed/runtime conditions; duplicate ticks, restarts, errors and late recovery are accurately recorded without duplicate exits or fabricated fills.

### Phase 5: Optional research and live execution

- Port Time Machine only after genuine NSE intraday history is available. Rebuild session splitting, time-of-day resampling and historical replay on NSE dates and completed bars; include fees/slippage, deterministic seeds and chronological evaluation. Label outputs as simulation estimates, separate from the existing probability calibration.
- Add NSE news/filing sources independently of SEC/Congress modules, with publication/ingestion timestamps and provider provenance.
- Build a dedicated Fyers execution adapter only if live execution is subsequently requested. Validate broker-supported products and order types, reconcile pending entries before flattening, handle partial fills/rejections/timeouts, and close only the remaining quantity. Revalidate current broker capabilities during that implementation.
- Bind any order confirmation to the exact ticket and expiry; reject changed or stale tickets. For automatic live square-off, define the authorized exit policy in advance. Do not copy Claude-specific permission-card assumptions into Codex.

Acceptance: research cannot change live eligibility or calibration; any live rollout first passes broker sandbox/paper and failure-recovery checks. This phase is outside the initial schedule/calendar patch.

## Verification and release gates

Use deterministic offline fixtures as the primary proof. A live quote smoke check can confirm identifier connectivity, but cannot establish holiday correctness or deadline reliability.

| Test area | Required cases |
| --- | --- |
| Time boundaries | 09:14:59 / 09:15; 09:29:59 / 09:30; existing 14:30 cutoff; hard 15:00 bound; 15:14:59 / 15:15; 15:29:59 / 15:30 |
| Timezone | Same instant in UTC/IST/another zone; host timezone changed; naive input rejected or explicitly localized at documented CLI boundary |
| Calendar | Official weekday holiday; ordinary weekend; declared special weekend; special close; year rollover; unknown coverage; unavailable schedule |
| Symbols | `RELIANCE.NS`, `TCS.NS`, `M&M.NS`, `BAJAJ-AUTO.NS`; no `-NS` or double suffix; Fyers conversion; index/exchange mismatch rejected; one position per instrument |
| Market data | Incomplete candle ignored; old-session data rejected; missing feed and rate-limit failure exposed |
| Exits | Paper long/short time exit; swing untouched; executed position not falsely closed; retries, startup after cutoff, worker overlap, stale price, closed exchange and unresolved exit |
| Evidence | Source event links, actual observation/fill timestamps, modeled costs, atomic rollback, immutable history and idempotent fills/exits |
| Scope regression | Same factors, thresholds, indicators and position sizes for identical inputs; preserved swing/offline analysis behavior |

Extend existing `tests/test_timing_enhancements.py`, `tests/test_intraday_pipeline.py`, `tests/test_architecture.py`, `tests/test_universe.py`, `tests/test_data_provider.py`, `tests/test_trade_lifecycle.py`, `tests/test_paper_ledger.py` and `tests/test_server_runtime.py`. Add focused calendar, adapter and scheduler tests for new behavior.

Run the existing project checks after implementation:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v --cov=core --cov-report=term-missing --cov-fail-under=80
.\.venv\Scripts\python.exe -m ruff check core/ tests/ run.py screener_v14_modular.py server.py scripts/ tools/ utils/
.\.venv\Scripts\python.exe -m mypy core/ run.py screener_v14_modular.py server.py scripts/ tools/ utils/ --ignore-missing-imports --disallow-untyped-defs --warn-return-any --warn-unused-ignores
Push-Location frontend
npm test
npm run build
Pop-Location
```

For any vendored upstream code, also run its actual suite: `python -m unittest discover -s tests -v` from its isolated source directory, plus the added NSE fixtures. Upstream uses `unittest`; it is not sufficient to assume every repo uses pytest. Keep network smoke checks separate from CI.

Release in small changes: (1) calendar/session foundation, (2) symbol/workflow adapter and skill, (3) paper exit scheduler, (4) optional research, (5) separately scoped live broker work. Keep new integration features disabled until their acceptance checks pass. Rollback disables wrappers/workers while preserving the ledger and surfacing any unresolved positions.

## Sources and review limits

- [Upstream source at the reviewed revision](https://github.com/Jakeschincariol/day-trader-skill/tree/3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd): skill layout, Python scripts, MIT license and offline unittest suite.
- [OpenAI: build skills](https://learn.chatgpt.com/docs/build-skills): current native Codex discovery paths and skill packaging.
- [OpenAI: convert Claude plugins](https://developers.openai.com/plugins/guides/submit-claude-plugin): adapting provider-specific skill instructions.
- [NSE market timings](https://www.nseindia.com/static/market-data/market-timings) and [exchange holiday information](https://www.nseindia.com/resources/exchange-communication-holidays/): schedule validation sources. 15:00 and 15:15 are this project's entry/exit policies, not universal broker deadlines.
- [pandas_market_calendars NSE implementation](https://github.com/rsheftel/pandas_market_calendars/blob/master/pandas_market_calendars/calendars/nse.py): verify the chosen pinned release and its supported dates before adoption.

This was a source and architecture review. No application code, runtime settings, database records or existing edits were changed; no trading endpoint was called. Project/upstream test suites were not run for this documentation-only change, and this plan does not assert that their current baselines pass.
