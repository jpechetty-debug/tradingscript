import test from 'node:test';
import assert from 'node:assert/strict';
import { emptyScanState, fetchResource, probabilityEvidence, regimeConfidenceEvidence, requestScan, snapshotFreshness } from '../src/evidence.js';

const now = Date.parse('2026-10-20T10:00:00Z');

test('regime strength is a score even when probability-like metadata is supplied', () => {
  assert.deepEqual(regimeConfidenceEvidence({ confidence: .88, confidence_status: 'HEURISTIC_UNVALIDATED' }),
    { text: '0.88', label: 'Heuristic · unvalidated' });
  for (const confidence_status of [undefined, 'CALIBRATED', 'UNKNOWN']) {
    assert.deepEqual(regimeConfidenceEvidence({ confidence: .88, confidence_status }),
      { text: '0.88', label: 'Unverified regime score' });
  }
  for (const confidence of [undefined, null, NaN, Infinity, '0.88', -1, 1.1]) {
    assert.equal(regimeConfidenceEvidence({ confidence }).text, 'Unavailable');
  }
});

test('scan requests require an accepted acknowledgement and surface all HTTP failures', async () => {
  const headers = { 'X-API-Key': 'test-only' };
  const signal = new AbortController().signal;
  for (const status of ['triggered', 'already_running']) {
    const result = await requestScan(headers, signal, async (url, options) => {
      assert.equal(url, '/api/scan/trigger');
      assert.equal(options.method, 'POST');
      assert.equal(options.headers, headers);
      assert.equal(options.signal, signal);
      return { ok: true, json: async () => ({ status }) };
    });
    assert.equal(result.status, status);
  }
  for (const status of [401, 403, 429, 500, 503]) {
    await assert.rejects(requestScan({}, undefined, async () => ({ ok: false, status,
      json: async () => { throw new Error('not JSON'); } })),
    status === 401 ? /Authorization failed/ : status === 403 ? /killswitch/ : status === 429 ? /rate limit/ : new RegExp(`HTTP ${status}`));
  }
  await assert.rejects(requestScan({}, undefined, async () => ({ ok: false, status: 503,
    json: async () => ({ detail: 'Engine startup has not completed' }) })), /startup/);
  await assert.rejects(requestScan({}, undefined, async () => ({ ok: true, json: async () => ({ status: 'unknown' }) })), /Invalid scan acknowledgement/);
  await assert.rejects(requestScan({}, undefined, async () => { throw new Error('Offline'); }), /Offline/);
});

test('unvalidated and legacy outputs do not claim calibrated probabilities', () => {
  assert.equal(probabilityEvidence({ prob_win: .63, probability_status: 'HEURISTIC_UNVALIDATED' }).text, '0.63');
  assert.equal(probabilityEvidence({ prob_win: .63 }).label, 'Unverified model output');
  assert.equal(probabilityEvidence({ prob_win: .63, probability_status: 'NEW_UNKNOWN_STATUS' }).text, '0.63');
  assert.equal(probabilityEvidence({ prob_win: .63, probability_status: 'CALIBRATED' }).text, '63%');
  assert.equal(probabilityEvidence({ prob_win: 0 }).text, '0.00');
});

test('missing, non-numeric and out-of-range probabilities stay unavailable', () => {
  for (const value of [undefined, null, NaN, Infinity, -1, 1.01, '0.63']) {
    assert.equal(probabilityEvidence({ prob_win: value }).value, null);
  }
  for (const status of ['UNUSED', 'UNAVAILABLE', 'NOT_APPLICABLE']) {
    assert.equal(probabilityEvidence({ prob_win: .8, probability_status: status }).text, 'Unavailable');
  }
});

test('snapshot freshness depends on the scan time, with explicit timezone and future checks', () => {
  assert.equal(snapshotFreshness('2026-10-20T09:59:00Z', now).state, 'recent');
  assert.equal(snapshotFreshness('2026-10-20T09:45:00Z', now).state, 'recent');
  assert.equal(snapshotFreshness('2026-10-20T09:44:59Z', now).state, 'stale');
  assert.equal(snapshotFreshness('2026-10-20T15:29:00+05:30', now).state, 'recent');
  assert.equal(snapshotFreshness('2026-10-20T10:02:00Z', now).state, 'future');
  for (const value of [null, '', 'invalidZ', '2026-10-20T10:00:00']) {
    assert.equal(snapshotFreshness(value, now).state, 'unknown');
  }
});

test('empty results distinguish initial load, failed refresh, scan failure, stale data and completed scans', () => {
  const scan = { last_scan_time: '2026-10-20T09:59:00Z' };
  assert.equal(emptyScanState('portfolio', null).title, 'Waiting for scan data');
  assert.equal(emptyScanState('portfolio', scan, { error: 'HTTP 401' }, now).title, 'Data unavailable');
  assert.equal(emptyScanState('portfolio', { ...scan, scan_error: 'Missing bars' }, {}, now).message, 'Missing bars');
  assert.equal(emptyScanState('portfolio', scan, {}, now + 3600000).title, 'No current scan results');
  assert.equal(emptyScanState('portfolio', scan, {}, now).title, 'No picks returned by this scan');
  assert.equal(emptyScanState('candidates', scan, {}, now).title, 'No candidates returned by this scan');
});

test('server recommendations distinguish unavailable data, limited coverage and a healthy empty scan', () => {
  const previous = { last_scan_time: '2026-10-19T16:30:00+05:30', data_quality: { coverage: { usable: 382, requested: 500 } } };
  assert.equal(emptyScanState('portfolio', { ...previous, recommendation_state: 'DATA_UNAVAILABLE' }, {}, now).title, 'Data unavailable');
  assert.deepEqual(emptyScanState('portfolio', { ...previous, recommendation_state: 'PARTIAL_COVERAGE' }, {}, now),
    { title: 'Partial coverage', message: '382 of 500 symbols usable' });
  assert.equal(emptyScanState('portfolio', { ...previous, recommendation_state: 'NO_SETUP' }, {}, now).title, 'No setup');
});

test('fetch failures stay failures, including auth, network and invalid JSON bodies', async () => {
  const controller = new AbortController();
  const headers = { 'X-API-Key': 'test-key' };
  const fetcher = async (url, options) => {
    assert.equal(url, '/api/evidence');
    assert.equal(options.headers, headers);
    assert.equal(options.signal, controller.signal);
    return { ok: true, json: async () => ({ status: 'MISSING' }) };
  };
  assert.deepEqual(await fetchResource('/api/evidence', headers, controller.signal, fetcher), { status: 'MISSING' });
  for (const status of [401, 403, 500]) {
    await assert.rejects(fetchResource('/api/scan', {}, undefined, async () => ({ ok: false, status })),
      status === 401 ? /Authorization failed/ : new RegExp(`HTTP ${status}`));
  }
  await assert.rejects(fetchResource('/api/scan', {}, undefined, async () => { throw new Error('Network offline'); }), /Network offline/);
  for (const data of [null, [], 'not data']) {
    await assert.rejects(fetchResource('/api/scan', {}, undefined, async () => ({ ok: true, json: async () => data })), /Invalid response/);
  }
});
