# Recovering a stale dashboard — 21 October 2026

The screenshot showed a 99-minute-old snapshot, PANIC, zero picks and a displayed regime confidence of 88%. A connected event stream means the connection is open. It does not run scans or establish current prices. The server runs an initial scan at startup; the dashboard's 15-second polling previously only reread that result.

## Apply and use the update

The production frontend bundle has been rebuilt locally. Restart the API server using your normal launch command so it loads the changed Python code, then reload the dashboard. If the old interface remains visible, hard-refresh the browser with Ctrl+F5.

1. Confirm the API key is accepted and the emergency killswitch permits scanning.
2. Select **Run fresh scan** in the evidence panel, or **Trigger Scan** in the header. During execution, the previous snapshot remains visible and is labeled accordingly.
3. Wait for completion. A successful scan publishes its timestamp, regime, candidates and portfolio together. The snapshot age should return to approximately zero minutes. The regime strength is displayed as a score such as **0.88**, with its validation status.
4. Optionally enable **Auto-scan every 5 min while this page is open**. This is off initially, stops while another scan or the killswitch is active, and resets when credentials change. It is a browser-session feature, not a background server scheduler; closing or suspending the page stops or delays it.
5. If a scan request fails, its error remains in the evidence panel. Authorization, rate-limit and startup failures are surfaced. Provider or benchmark failures appear as scan errors and retain the earlier snapshot's timestamp. Resolve the reported issue and request another scan.

If rebuilding the frontend elsewhere, run from the repository root:

```powershell
Set-Location frontend
npm run build
Set-Location ..
```

A new scan can still classify PANIC and return zero picks. The existing classification and entry restrictions are unchanged. Rule confirmation describes detection logic, including immediate PANIC confirmation; it does not establish predictive accuracy. Scan age is separate from market-bar freshness.

## Historical research inputs

The evidence panel's historical audit describes saved research inputs. A new operational scan does not replace those datasets. The audited membership builder is limited to March 2022; extending an open-ended row does not supply later membership evidence.

To repair the historical evidence, obtain the actual constituent baseline and dated changes through the research period, resolve overlapping intervals against their sources, and supply the missing index, sector, surveillance, earnings and other strategy-required feeds. Preserve publication and ingestion timestamps, source identifiers and revisions. Price history must cover the relevant members, including renamed and delisted securities, the required lookbacks and missing benchmark sessions. Missing observation timing needs source evidence rather than a newly invented historical timestamp.

After preparing genuine local inputs, run the existing audit with your actual paths:

```powershell
.venv\Scripts\python.exe scripts\audit_research_coverage.py --snapshot "PATH_TO_PRICES.pkl" --membership "PATH_TO_MEMBERS.csv" --feeds "PATH_TO_FEED_DIRECTORY" --out artifacts\coverage_audit\updated-inputs
```

The `PATH_TO_...` values are placeholders. The snapshot must be a trusted local ticker-to-DataFrame pickle. Feed names, manifest and columns follow [the V2 schemas](swing-v2.md) and [the alpha feed extensions](alpha-roadmap.md). Provide a justified supported-through boundary for the particular membership source if applicable; the legacy March 2022 declaration is not evidence about a replacement dataset.

Review `report.md`, `daily_coverage.csv`, `feed_coverage.csv`, `ingestion_audit.csv` and `unavailable_intervals.csv`. The dashboard discovers saved coverage audits under the application's artifacts directory and selects the validated report with the latest audited end date. Valid local timestamps alone do not certify complete historical knowledge or profitability. [The existing coverage findings](coverage-audit-2026-10-20.md) give the specific unavailable intervals.

## Changes and verification

- Stale, failed and in-progress scan regimes display historical guidance and require a fresh scan. The regime banner uses the same scan payload as the picks, without falling back to a separately fetched status regime.
- Regime confidence uses an explicitly unvalidated or unverified score. Missing values remain unavailable, and rule confirmation is labeled separately.
- A scan with no regime, or a formatting failure, cannot update the timestamp or partially replace the earlier snapshot. Cancellation is checked again immediately before publication.
- Completion/failure events refresh results even when an earlier poll is in flight. Generic HTTP failures no longer look like accepted scan requests.
- **119 focused Python checks passed** for publication, snapshots, dashboard evidence, regime classification and scan tracking. **50 API integration checks passed**, including server lifecycle, killswitch, trade journal and SSE selections. **20 frontend tests passed**; `npm run build`, configured Ruff and strict Mypy passed (78 Python source files). This is focused verification, not a full-suite result. No live market-provider scan or interactive browser execution was used to certify freshness.

The initial Python run failed to create its default temporary folder. A subsequent sandbox run stalled before application execution because Windows `asyncio` could not establish its local socket pair. The passing runs used explicit workspace temporary folders outside that sandbox restriction. The application instance isolation test now supplies a valid mock regime; a missing regime is deliberately tested as failure in `tests/test_scan_publication.py`.
