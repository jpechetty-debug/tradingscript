import { after, test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';
import { emptyScanState } from '../src/evidence.js';

// Compile and render the production JSX components using the existing Vite runtime.
const vite = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)), configFile: false,
  server: { middlewareMode: true, watch: null }, appType: 'custom', logLevel: 'silent',
});
after(() => vite.close());
const load = async (name) => (await vite.ssrLoadModule(`/src/components/${name}.jsx`)).default;
const [Portfolio, Candidates, Modal, Evidence, Header, Regime, OpeningChecks] = await Promise.all(
  ['PortfolioTable', 'CandidatesTable', 'FactorAttributionModal', 'EvidencePanel', 'Header', 'RegimeBanner', 'OpeningChecks'].map(load));
const { default: Decisions, ScanSummary } = await vite.ssrLoadModule('/src/components/ScanDecisions.jsx');
const render = (Component, props) => renderToStaticMarkup(React.createElement(Component, props));
const now = Date.parse('2026-10-20T10:00:00Z');
const row = { ticker: 'EXAMPLE', direction: 'LONG', prob_win: .63,
  probability_status: 'HEURISTIC_UNVALIDATED', strategy_id: 'leader_pullback', strategy_version: 'v1',
  entry: 100, stop: 95, t1: 110, expectancy_r: .5, rr_t1: 2 };
const views = [[Portfolio, { portfolio: [row] }], [Candidates, { candidates: [row] }],
  [Modal, { isOpen: true, tickerData: row }]];

test('opening checks show the plan and the recorded expiry reason', () => {
  const check = { ticker: 'EXAMPLE', state: 'EXPIRED', reason: 'OPEN_ABOVE_RANGE', entry_min: 98, entry_max: 101,
    stop: 95, target: 110, opening_price: 103, expires_at: '2026-11-30T09:20:00+05:30', price_source: 'FYERS_QUOTES' };
  const html = render(OpeningChecks, { checks: [check] });
  assert.match(html, /Entry range.*Stop.*Target.*Expiry.*Actual open/);
  assert.match(html, /₹98\.00.*₹101\.00.*₹95\.00.*₹110\.00.*09:20 IST.*₹103\.00/);
  assert.match(html, /Expired.*Opened above the entry range/);
  const elapsed = render(OpeningChecks, { checks: [{ ...check, state: 'OPEN_IN_RANGE', reason: 'OPEN_IN_RANGE' }],
    now: Date.parse(check.expires_at) });
  assert.match(elapsed, /Expired.*The opening window ended/);
});

test('both tables and the factor modal label heuristic scores and strategy identity', () => {
  for (const [Component, props] of views) {
    const html = render(Component, props);
    assert.match(html, /Heuristic · unvalidated/);
    assert.match(html, /0\.63/);
    assert.match(html, /Strategy: leader_pullback/);
    assert.match(html, /v1/);
    assert.doesNotMatch(html, /63%|P\(WIN\)|P\(Win\)|calibrated Kelly/);
  }
});

test('summary shows actual checks and symbol decisions include names absent from the scored candidates', () => {
  const selected = { ticker: 'EXAMPLE', outcome: 'selected', stage: 'portfolio', reason: 'Ranked 1 of 2 new candidates.' };
  const excluded = { ticker: 'NOHISTORY', outcome: 'excluded', stage: 'data_quality', reason: 'No daily candles were returned.' };
  const count = (passed, checked, bypassed = 0) => ({ passed, checked, bypassed });
  const report = {
    universe: 2, symbols: [selected, excluded],
    stages: { data_quality: count(1, 2), liquidity: count(0, 0, 1),
      regime: count(1, 1), scoring: count(1, 1), portfolio: count(1, 1) },
  };
  const summary = render(ScanSummary, { scan: { decision_report: report, scan_error: 'Provider unavailable' } });
  assert.match(summary, /Scan summary/);
  assert.match(summary, /1 \/ 2/);
  assert.match(summary, /0 checked/);
  assert.match(summary, /1 bypassed/);
  assert.match(summary, /Previous scan/);
  assert.match(render(Decisions, { report }), /NOHISTORY.*Excluded.*Data quality.*No daily candles were returned/);
  assert.match(render(Decisions, {}), /Run a fresh scan/);
  assert.match(render(Portfolio, { portfolio: [{ ...row, decision: selected }] }), /Selected · .*Ranked 1 of 2/);
});

test('legacy metadata stays unverified and absent values never become 0%', () => {
  for (const Component of [Portfolio, Candidates]) {
    const key = Component === Portfolio ? 'portfolio' : 'candidates';
    const legacy = render(Component, { [key]: [{ ...row, strategy_id: null, strategy_version: null, probability_status: undefined }] });
    assert.match(legacy, /Unverified model output/);
    assert.match(legacy, /Strategy: Not reported/);
    const missing = render(Component, { [key]: [{ ...row, prob_win: null }] });
    assert.match(missing, /Probability unavailable/);
    assert.doesNotMatch(missing, />0%<|>63%</);
    const calibrated = render(Component, { [key]: [{ ...row, probability_status: 'CALIBRATED' }] });
    assert.match(calibrated, /63%/);
    assert.match(calibrated, /Calibrated estimate/);
  }
});

test('the evidence panel exposes missing feeds and the historical scope', () => {
  const html = render(Evidence, { now, audit: { start: '2021-10-04', end: '2026-10-01',
    feeds: { earnings: 'MISSING', fundamentals: 'INVALID', indices: 'VALID_RECORDED_TIMESTAMPS_NOT_PROVIDER_VERIFIED' },
    membership_status_sessions: { UNAVAILABLE_STALE_MEMBERSHIP: 1117 },
    membership_integrity_sessions: { OVERLAPPING_INTERVALS: 1222 },
    price_asof_status: 'UNAVAILABLE_PRICE_OBSERVATION_TIMESTAMPS', missing_benchmark_sessions: ['2026-05-01'] } });
  assert.match(html, /Research inputs incomplete/);
  assert.match(html, /Missing or invalid feeds: Earnings, Fundamentals/);
  assert.match(html, /not the current scan&#x27;s required feeds/);
  assert.match(html, /Membership stale in 1,117/);
  assert.match(html, /Overlapping membership/);
  assert.match(html, /price-ingestion timing is unavailable/);
  assert.match(html, /Benchmark bars missing in 1/);
});

test('a successful refresh cannot make an old snapshot fresh', () => {
  const html = render(Evidence, { now, scan: { last_scan_time: '2026-10-20T09:00:00Z' },
    requests: { scan: { lastSuccess: now } } });
  assert.match(html, /Stale snapshot · 60 min/);
  assert.match(html, /not market-bar freshness/);
  assert.match(html, /Research coverage not reported/);
});

test('market data evidence distinguishes a fresh run with stale candles, partial coverage, and zero picks', () => {
  const benchmark = { symbol: '^NSEI', source: 'fyers', session: '2026-10-19',
    completed_at: '2026-10-19T15:35:00+05:30', status: 'STALE' };
  const scan = { last_scan_time: '2026-10-20T09:59:00Z', data_quality: { status: 'STALE',
    expected_session: '2026-10-20', benchmark, coverage: { requested: 3, usable: 0, stale: 2, missing: 1, unusable: 0 } } };
  const renderPanel = (quality) => render(Evidence, { now, scan: { ...scan, data_quality: quality } });
  const stale = renderPanel(scan.data_quality);
  assert.match(stale, /Snapshot age · 1 min/);
  assert.match(stale, /Stale data/);
  assert.match(stale, /Benchmark \^NSEI/);
  assert.match(stale, /Fyers · Stale/);
  assert.match(stale, /0 of 3 symbols usable/);
  assert.equal(emptyScanState('portfolio', scan, {}, now).title, 'Stale data');

  const partial = { ...scan.data_quality, status: 'PARTIAL', coverage: { requested: 3, usable: 2, stale: 0, missing: 1, unusable: 0 } };
  assert.match(renderPanel(partial), /2 of 3 symbols usable/);
  assert.equal(emptyScanState('portfolio', { ...scan, data_quality: partial }, {}, now).title, 'Partial scan coverage');
  const current = { ...scan.data_quality, status: 'CURRENT', coverage: { requested: 3, usable: 3, stale: 0, missing: 0, unusable: 0 } };
  const empty = emptyScanState('portfolio', { ...scan, data_quality: current }, {}, now);
  assert.match(render(Portfolio, { portfolio: [], emptyState: empty }), /No picks returned.+full universe coverage/);
  for (const [Component, key] of [[Portfolio, 'portfolio'], [Candidates, 'candidates']]) {
    const html = render(Component, { [key]: [{ ...row, daily_candle: { ...benchmark, source: 'yfinance_cache' } }] });
    assert.match(html, /2026-10-19T15:35:00\+05:30/);
    assert.match(html, /Yahoo Finance cache · Stale/);
  }
});

test('unknown, invalid and future scan timestamps remain explicit', () => {
  for (const timestamp of [null, 'badZ', '2026-10-20T09:59:00']) {
    assert.match(render(Evidence, { now, scan: { last_scan_time: timestamp } }), /Snapshot time unavailable/);
  }
  assert.match(render(Evidence, { now, scan: { last_scan_time: '2026-10-20T10:02:00Z' } }), /ahead of this device/);
  assert.match(render(Evidence, { now, audit: { status: 'UNAVAILABLE_INVALID_AUDIT' } }), /saved audit could not be validated/);
});

test('failed refreshes remain visible alongside retained results', () => {
  const html = render(Evidence, { now, requests: {
    scan: { error: 'Authorization failed' }, audit: { error: 'Network offline' } } });
  assert.match(html, /role="alert"/);
  assert.match(html, /retained data may be old/);
  assert.match(html, /scan: Authorization failed/);
  assert.match(html, /audit: Network offline/);
  assert.match(render(Evidence, { now, scan: { scan_error: 'Required price bars missing' } }), /Scan failed: Required price bars missing/);
});

test('empty table copy distinguishes loading, failed refreshes, stale scans and true empty selections', () => {
  for (const Component of [Portfolio, Candidates]) {
    const kind = Component === Portfolio ? 'portfolio' : 'candidates';
    for (const [scan, request] of [[null, {}], [null, { error: 'Unauthorized' }],
      [{ last_scan_time: '2026-10-20T09:00:00Z' }, {}], [{ last_scan_time: '2026-10-20T09:59:00Z' }, {}]]) {
      const state = emptyScanState(kind, scan, request, now);
      const html = render(Component, { [kind]: [], emptyState: state });
      assert.ok(html.includes(state.title));
      assert.doesNotMatch(html, /cleared probability thresholds|regime restricts exposure/);
    }
  }
});

test('connection status makes no claim about data freshness or unknown regime state', () => {
  const html = render(Header, { status: null, isSseConnected: true, apiKey: '' });
  assert.match(html, /EVENT STREAM CONNECTED/);
  assert.match(html, /REGIME STATUS UNKNOWN/);
  assert.doesNotMatch(html, /LIVE ADAPTIVE|REAL-TIME SSE/);
});

test('the stale panic screenshot shows historical guidance and a recovery action', () => {
  const scanTime = new Date(now - 99 * 60_000).toISOString();
  const html = render(Regime, { now, scanTime, regime: { regime: 'PANIC', label: 'PANIC',
    confidence: .88, confidence_status: 'HEURISTIC_UNVALIDATED', breadth: .16,
    confirmed: true, is_tradeable: false, strategy_hint: 'NO TRADE — protect capital' } });
  assert.match(html, /Historical Scan Regime/);
  assert.match(html, /Stale snapshot · 99 min/);
  assert.match(html, /0\.88/);
  assert.match(html, /Heuristic · unvalidated/);
  assert.match(html, /Rule confirmed/);
  assert.match(html, /Historical Strategy Guidance/);
  assert.match(html, /FRESH SCAN REQUIRED/);
  assert.doesNotMatch(html, /88%|Confirmed Regime|ACTIVE TRADING PERMITTED/);
  const panel = render(Evidence, { now, scan: { last_scan_time: scanTime }, onRescan() {}, onAutoScanChange() {} });
  assert.match(panel, /Run fresh scan/);
  assert.match(panel, /Auto-scan every 5 min while this page is open/);
  assert.match(panel, /Polling refreshes the display/);
});

test('fresh, failed, in-progress and missing-time regimes have distinct guidance', () => {
  const props = { now, scanTime: new Date(now - 60_000).toISOString(),
    regime: { regime: 'RANGE', confidence: .55, confirmed: true, is_tradeable: true } };
  assert.match(render(Regime, props), /SCAN RULES ALLOW ENTRIES/);
  for (const extra of [{ scanError: 'Provider down' }, { requestError: 'Authorization failed' },
    { scanTime: undefined }, { isScanning: true }]) {
    const html = render(Regime, { ...props, ...extra });
    assert.match(html, /FRESH SCAN REQUIRED/);
    assert.doesNotMatch(html, /SCAN RULES ALLOW ENTRIES/);
  }
  assert.match(render(Regime, { ...props, regime: { regime: 'RANGE' } }), /Regime score unavailable/);
});

test('rescan recovery stays disabled during a scan or killswitch and errors persist', () => {
  for (const flags of [{ isScanning: true }, { isKilled: true }]) {
    const html = render(Evidence, { ...flags, onRescan() {}, scanRequestError: 'Engine startup has not completed' });
    assert.match(html, /disabled=""/);
    assert.match(html, /role="alert"/);
    assert.match(html, /Engine startup has not completed/);
  }
  assert.match(render(Header, { status: { regime_locked: false }, apiKey: '' }), /REGIME UNLOCKED/);
});

test('evidence panel surfaces advisory news and surveillance review flags', () => {
  const unavailable = render(Evidence, { now });
  assert.match(unavailable, /Advisory review not fetched/);
  assert.match(unavailable, /Never boosts scores/);

  const flagged = render(Evidence, {
    now,
    news: {
      status: 'AVAILABLE',
      summary: { checked: 2, review_count: 1, pass_count: 1, surveillance_flagged: 1, surveillance_unverified: 0 },
      tickers: [
        { ticker: 'INFY.NS', verdict: 'REVIEW', summary: 'Red flag: regulatory filing', surveillance: { status: 'FLAGGED_ASM' } },
        { ticker: 'TCS.NS', verdict: 'PASS', summary: 'No red flags', surveillance: { status: 'CLEAR' } },
      ],
    },
  });
  assert.match(flagged, /1 REVIEW · 1 surveillance flagged/);
  assert.match(flagged, /INFY\.NS: Red flag: regulatory filing/);
  assert.match(flagged, /Advisory only · 2 checked/);
});
