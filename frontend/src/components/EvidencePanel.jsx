import React, { useState } from 'react';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { coverageLabel, FEED_LABELS, MARKET_DATA_LABELS, RECOMMENDATION_LABELS, snapshotFreshness } from '../evidence';
import DailyCandleEvidence from './DailyCandleEvidence';

export default function EvidencePanel({ scan, audit, news = null, requests = {}, now = Date.now(),
  isScanning = false, isKilled = false, onRescan, onRefreshNews, isRefreshingNews = false, newsError = null,
  scanRequestError, autoScan = false, onAutoScanChange }) {
  const [expanded, setExpanded] = useState(false);
  const freshness = snapshotFreshness(scan?.last_scan_time, now);
  const quality = scan?.data_quality;
  const coverage = quality?.coverage;
  const paper = scan?.forward_paper_evidence;
  const newsSummary = news?.summary;
  const newsAvailable = news?.status === 'AVAILABLE' && newsSummary;
  const flaggedNews = (news?.tickers || []).filter(item =>
    item.verdict === 'REVIEW' || item.surveillance?.status === 'FLAGGED_ASM' || item.surveillance?.status === 'FLAGGED_GSM');
  const errors = Object.entries(requests).filter(([, request]) => request.error);
  const feedEntries = Object.entries(audit?.feeds || {});
  const missing = feedEntries.filter(([, status]) => !String(status).startsWith('VALID_'));
  const membership = audit?.membership_status_sessions || {};
  const overlaps = audit?.membership_integrity_sessions?.OVERLAPPING_INTERVALS || 0;
  const hasAudit = audit?.start && audit?.end;
  const hasDanger = Boolean(scanRequestError || scan?.scan_error || newsSummary?.surveillance_flagged > 0 || errors.length > 0);

  return (
    <section
      className={`evidence-panel card desk-stage-4 ${hasDanger ? 'has-danger' : ''}`}
      aria-label="Strategy and evidence status"
    >
      <div className="evidence-dock-bar">
        <div className="evidence-dock-pills">
          <span className={`metric-pill ${freshness.state === 'recent' ? 'green' : 'amber'}`}>
            {freshness.label}
          </span>
          <span className={`metric-pill ${quality?.status === 'CURRENT' ? 'green' : 'amber'}`}>
            {RECOMMENDATION_LABELS[scan?.recommendation_state] || MARKET_DATA_LABELS[quality?.status] || MARKET_DATA_LABELS.UNKNOWN}
          </span>
          <span className={`metric-pill ${newsAvailable ? ((newsSummary.review_count > 0 || newsSummary.surveillance_flagged > 0) ? 'amber' : 'green') : 'cyan'}`}>
            {newsAvailable
              ? `NEWS: ${newsSummary.review_count} REVIEW · ${newsSummary.surveillance_flagged} SURV`
              : 'NEWS: NOT FETCHED'}
          </span>
          {missing.length > 0 && (
            <span className="metric-pill amber">AUDIT: {missing.length} MISSING</span>
          )}
        </div>

        <div className="evidence-dock-actions">
          {onRescan && (
            <button className="btn primary" onClick={onRescan} disabled={isScanning || isKilled}>
              {isScanning ? 'Scan in progress…' : 'Run fresh scan'}
            </button>
          )}
          {onRefreshNews && (
            <button className="btn" onClick={onRefreshNews} disabled={isRefreshingNews}>
              {isRefreshingNews ? 'Checking news…' : 'Check filings & news'}
            </button>
          )}
          <button
            className="btn"
            type="button"
            onClick={() => setExpanded(prev => !prev)}
            aria-expanded={expanded}
          >
            {expanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            <span>{expanded ? 'Hide dock' : 'Audit dock'}</span>
          </button>
        </div>
      </div>

      {scanRequestError && (
        <p className="evidence-status amber" role="alert" style={{ padding: '8px 16px', borderBottom: '1px solid var(--border)', margin: 0 }}>
          {scanRequestError}
        </p>
      )}
      {scan?.scan_error && (
        <p className="evidence-status amber" role="alert" style={{ padding: '8px 16px', borderBottom: '1px solid var(--border)', margin: 0 }}>
          Scan failed: {scan.scan_error}
        </p>
      )}
      {newsError && (
        <p className="evidence-status amber" role="alert" style={{ padding: '8px 16px', borderBottom: '1px solid var(--border)', margin: 0 }}>
          {newsError}
        </p>
      )}

      <div className={`evidence-grid ${expanded ? '' : 'is-collapsed'}`}>
        <div>
          <h2>Scan snapshot</h2>
          <p className={`evidence-status ${freshness.state === 'recent' ? 'cyan' : 'amber'}`}>{freshness.label}</p>
          <p className="evidence-detail">{freshness.timestamp !== null
            ? `Completed ${new Date(freshness.timestamp).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata' })} IST`
            : 'A successful refresh does not establish a current scan.'}</p>
          <p className="evidence-detail">Snapshots older than 15 minutes are flagged. This measures scan age, not market-bar freshness.</p>
          <p className="evidence-detail">Polling refreshes the display. Run a scan to update the results.</p>
          {isKilled && <p className="evidence-detail">Scanning is blocked by the emergency killswitch.</p>}
          {onAutoScanChange && <label className="evidence-detail" style={{ display: 'flex', alignItems: 'center', gap: '8px', marginTop: '10px', cursor: 'pointer' }}>
            <input type="checkbox" checked={autoScan} disabled={isKilled} style={{ width: 'auto', margin: 0 }}
              onChange={event => onAutoScanChange(event.target.checked)} />{' '}
            <span>Auto-scan every 5 min while this page is open</span>
          </label>}
        </div>
        <div>
          <h2>Market data</h2>
          <p className={`evidence-status ${quality?.status === 'CURRENT' ? 'cyan' : 'amber'}`}>
            {RECOMMENDATION_LABELS[scan?.recommendation_state] || MARKET_DATA_LABELS[quality?.status] || MARKET_DATA_LABELS.UNKNOWN}
          </p>
          <p className="evidence-detail">Expected completed NSE session · {quality?.expected_session || 'Unavailable'}</p>
          <p className="evidence-detail"><DailyCandleEvidence candle={quality?.benchmark}
            label={quality?.benchmark?.symbol ? `Benchmark ${quality.benchmark.symbol}` : 'Benchmark'} /></p>
          <p className="evidence-detail">{coverageLabel(coverage)}</p>
          {coverage?.usable != null && coverage.usable < coverage.requested && (
            <p className="evidence-detail">{coverage.stale} stale · {coverage.missing} missing · {coverage.unusable} unusable</p>
          )}
        </div>
        <div>
          <h2>Model estimates</h2>
          <p className="evidence-status amber">Recommendations require evidence</p>
          <p className="evidence-detail">Heuristic and unverified outputs are shown as scores. Only explicitly calibrated estimates use percentages.</p>
          <p className="evidence-detail">Picks are recommendations. Fill history is recorded separately.</p>
          {paper && <p className="evidence-detail">Forward paper trades reconciled · {paper.qualified_closed_trades}</p>}
        </div>
        <div>
          <h2>Historical research inputs</h2>
          {hasAudit ? <>
            <p className={`evidence-status ${missing.length ? 'amber' : 'cyan'}`}>{missing.length ? 'Research inputs incomplete' : 'Local evidence · verification pending'}</p>
            <p className="evidence-detail">Audit period: {audit.start} – {audit.end}. These findings describe research snapshots, not the current scan's required feeds.</p>
            {missing.length > 0 && <p className="evidence-detail">Missing or invalid feeds: {missing.map(([name]) => FEED_LABELS[name] || name).join(', ')}.</p>}
            {membership.UNAVAILABLE_STALE_MEMBERSHIP > 0 && <p className="evidence-detail">Membership stale in {membership.UNAVAILABLE_STALE_MEMBERSHIP.toLocaleString('en-IN')} audited sessions.</p>}
            {overlaps > 0 && <p className="evidence-detail">Overlapping membership intervals reported.</p>}
            {audit.missing_benchmark_sessions?.length > 0 && <p className="evidence-detail">Benchmark bars missing in {audit.missing_benchmark_sessions.length} audited sessions.</p>}
            {audit.price_asof_status?.startsWith('UNAVAILABLE') && <p className="evidence-detail">Historical price-ingestion timing is unavailable.</p>}
            {audit.unreadable_reports > 0 && <p className="evidence-detail">Some audit reports could not be read.</p>}
          </> : <>
            <p className="evidence-status amber">Research coverage not reported</p>
            <p className="evidence-detail">{audit?.status === 'UNAVAILABLE_INVALID_AUDIT'
              ? 'The saved audit could not be validated.' : 'No usable research coverage audit has been received.'}</p>
          </>}
        </div>
        <div>
          <h2>News &amp; surveillance</h2>
          {newsAvailable ? <>
            <p className={`evidence-status ${(newsSummary.review_count > 0 || newsSummary.surveillance_flagged > 0) ? 'amber' : 'cyan'}`}>
              {newsSummary.review_count > 0 || newsSummary.surveillance_flagged > 0
                ? `${newsSummary.review_count} REVIEW · ${newsSummary.surveillance_flagged} surveillance flagged`
                : `No red flags · ${newsSummary.pass_count} PASS`}
            </p>
            <p className="evidence-detail">
              Advisory only · {newsSummary.checked} checked · {newsSummary.surveillance_unverified} surveillance unverified.
            </p>
            {flaggedNews.slice(0, 3).map(item => (
              <p key={item.ticker} className="evidence-detail">{item.ticker}: {item.summary}</p>
            ))}
          </> : <>
            <p className="evidence-status amber">Advisory review not fetched</p>
            <p className="evidence-detail">Checks NSE Reg. 30 filings, India headlines, and ASM/GSM lists. Never boosts scores.</p>
          </>}
        </div>
      </div>

      {errors.length > 0 && <div className="refresh-errors" role="alert">
        <strong>Refresh incomplete · retained data may be old</strong>
        <ul>{errors.map(([name, request]) => <li key={name}>{name}: {request.error}</li>)}</ul>
      </div>}
    </section>
  );
}
