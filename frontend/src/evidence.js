export const SNAPSHOT_STALE_MS = 15 * 60 * 1000;
export const AUTO_SCAN_MS = 5 * 60 * 1000;

export function regimeConfidenceEvidence(regime = {}) {
  const value = regime.confidence;
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    return { text: 'Unavailable', label: 'Regime score unavailable' };
  }
  return { text: value.toFixed(2), label: regime.confidence_status === 'HEURISTIC_UNVALIDATED'
    ? 'Heuristic · unvalidated' : 'Unverified regime score' };
}

export async function requestScan(headers, signal, fetcher = fetch) {
  const response = await fetcher('/api/scan/trigger', { method: 'POST', headers, signal });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const messages = { 401: 'Authorization failed. Check your API key.',
      403: 'Scan blocked by the emergency killswitch.', 429: 'Scan rate limit reached. Try again shortly.' };
    throw new Error(messages[response.status] || data?.detail || `Scan request failed (HTTP ${response.status})`);
  }
  if (!['triggered', 'already_running'].includes(data?.status)) throw new Error('Invalid scan acknowledgement');
  return data;
}

export function probabilityEvidence(item = {}) {
  const status = item.probability_status || 'UNVERIFIED';
  const value = typeof item.prob_win === 'number' && Number.isFinite(item.prob_win)
    && item.prob_win >= 0 && item.prob_win <= 1 ? item.prob_win : null;
  if (value === null || ['UNAVAILABLE', 'UNUSED', 'NOT_APPLICABLE'].includes(status)) {
    return { value: null, text: 'Unavailable', label: 'Probability unavailable', tone: 'muted' };
  }
  if (['CALIBRATED', 'CALIBRATED_OUT_OF_SAMPLE'].includes(status)) {
    return { value, text: `${(value * 100).toFixed(0)}%`, label: 'Calibrated estimate', tone: 'cyan' };
  }
  if (status === 'HEURISTIC_UNVALIDATED') {
    return { value, text: value.toFixed(2), label: 'Heuristic \u00b7 unvalidated', tone: 'amber' };
  }
  return { value, text: value.toFixed(2), label: 'Unverified model output', tone: 'amber' };
}

export function snapshotFreshness(timestamp, now = Date.now()) {
  if (typeof timestamp !== 'string' || !/(Z|[+-]\d{2}:\d{2})$/i.test(timestamp)) {
    return { state: 'unknown', label: 'Snapshot time unavailable', timestamp: null };
  }
  const parsed = Date.parse(timestamp);
  if (!Number.isFinite(parsed)) return { state: 'unknown', label: 'Snapshot time unavailable', timestamp: null };
  if (parsed > now + 60_000) return { state: 'future', label: 'Snapshot time is ahead of this device', timestamp: parsed };
  const minutes = Math.floor(Math.max(0, now - parsed) / 60_000);
  const stale = now - parsed > SNAPSHOT_STALE_MS;
  return { state: stale ? 'stale' : 'recent', label: `${stale ? 'Stale snapshot' : 'Snapshot age'} \u00b7 ${minutes} min`, timestamp: parsed };
}

export function emptyScanState(kind, scan, request = {}, now = Date.now()) {
  if (request.error) return { title: 'Data unavailable', message: 'The latest scan could not be refreshed.' };
  if (scan?.is_scanning) return { title: 'Scan in progress', message: 'Waiting for the new scan results.' };
  if (scan?.recommendation_state === 'DATA_UNAVAILABLE') return { title: 'Data unavailable',
    message: scan.scan_error || 'Recommendations require a current Nifty 50 candle and usable stock candles.' };
  if (!scan || !scan.last_scan_time) return { title: 'Waiting for scan data', message: 'No completed snapshot has been received.' };
  const quality = scan.data_quality;
  if (scan.recommendation_state === 'PARTIAL_COVERAGE') return { title: 'Partial coverage',
    message: coverageLabel(quality?.coverage) };
  if (scan.recommendation_state === 'NO_SETUP') return { title: 'No setup',
    message: scan.regime?.is_tradeable === false ? 'The regime blocked new positions.' : 'No picks qualified with current market data.' };
  if (kind === 'portfolio' && scan.opening_checks?.length) return { title: 'No active picks',
    message: 'See opening checks for the entry range, expiry and status.' };
  if (scan.scan_error) return { title: 'Scan failed', message: scan.scan_error };
  if (quality?.status === 'STALE') return { title: 'Stale data',
    message: 'The scan is missing current daily candles. See market data coverage above.' };
  if (quality?.status === 'PARTIAL') return { title: 'Partial scan coverage',
    message: `${coverageLabel(quality.coverage)}. Results reflect the inputs available to the scan.` };
  const freshness = snapshotFreshness(scan.last_scan_time, now);
  if (freshness.state !== 'recent') return { title: 'No current scan results', message: freshness.label };
  return { title: kind === 'portfolio' ? 'No picks returned by this scan' : 'No candidates returned by this scan',
    message: quality?.status === 'CURRENT'
      ? `The scan completed with current daily candles and full universe coverage.${scan.regime?.is_tradeable === false ? ' The regime blocked new positions.' : ''}`
      : 'Market data freshness and coverage are unverified for this scan.' };
}

export function coverageLabel(coverage) {
  if (coverage?.usable == null) return 'Usable coverage unavailable';
  return `${coverage.usable} of ${coverage.requested} symbols usable`;
}

export const MARKET_DATA_LABELS = {
  CURRENT: 'Current daily candles', STALE: 'Stale data',
  PARTIAL: 'Partial scan coverage', UNKNOWN: 'Market data unverified',
};

export const RECOMMENDATION_LABELS = {
  DATA_UNAVAILABLE: 'Data unavailable', PARTIAL_COVERAGE: 'Partial coverage', NO_SETUP: 'No setup',
  NO_ACTIVE_PICKS: 'No active picks',
};

export function openingWindowEnded(check, now) {
  return check?.state === 'OPEN_IN_RANGE' && Date.parse(check.expires_at) <= now;
}

export const FEED_LABELS = {
  indices: 'Index history', sectors: 'Sector mappings', surveillance: 'Surveillance',
  earnings: 'Earnings', delivery: 'Delivery', fundamentals: 'Fundamentals', flows: 'Instrument flows',
};

export async function fetchResource(url, headers, signal, fetcher = fetch) {
  const response = await fetcher(url, { headers, signal });
  if (!response.ok) {
    throw new Error(response.status === 401 ? 'Authorization failed' : `Refresh failed (HTTP ${response.status})`);
  }
  const data = await response.json();
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('Invalid response');
  return data;
}
