import React from 'react';
import { TrendingUp, Activity, AlertTriangle, ShieldCheck, Gauge } from 'lucide-react';
import { MARKET_DATA_LABELS, RECOMMENDATION_LABELS, regimeConfidenceEvidence, snapshotFreshness } from '../evidence';

export default function RegimeBanner({ regime, scanTime, scanError, requestError, dataQuality,
  recommendationState, isScanning = false, now = Date.now() }) {
  if (!regime) {
    return (
      <section className="regime-tape desk-stage-2" style={{ gridTemplateColumns: '1fr', borderLeftColor: 'var(--border-active)' }}>
        <div style={{ textAlign: 'center', padding: '18px' }}>
          <p className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
            {recommendationState === 'DATA_UNAVAILABLE' ? 'Market regime unavailable' : 'Awaiting initial scan regime data...'}
          </p>
        </div>
      </section>
    );
  }

  const getRegimeTheme = (type) => {
    switch (type) {
      case 'TREND_UP':
        return { color: 'var(--green)', icon: <TrendingUp size={14} /> };
      case 'TREND_DOWN':
      case 'PANIC':
        return { color: 'var(--red)', icon: <AlertTriangle size={14} /> };
      case 'EXPANSION':
        return { color: 'var(--signal)', icon: <Activity size={14} /> };
      case 'RANGE':
      default:
        return { color: 'var(--amber)', icon: <Gauge size={14} /> };
    }
  };

  const theme = getRegimeTheme(regime.regime);
  const breadthPct = ((regime.breadth || 0) * 100).toFixed(0);
  const confidence = regimeConfidenceEvidence(regime);
  const freshness = snapshotFreshness(scanTime, now);
  const limitedData = dataQuality && dataQuality.status !== 'CURRENT';
  const unavailable = recommendationState ? recommendationState === 'DATA_UNAVAILABLE' : limitedData;
  const current = freshness.state === 'recent' && !scanError && !requestError && !isScanning && !unavailable;
  const snapshotNotice = isScanning ? 'Scan in progress · showing previous snapshot'
    : scanError || requestError ? 'Latest scan or refresh failed · showing previous snapshot'
      : limitedData ? RECOMMENDATION_LABELS[recommendationState] || MARKET_DATA_LABELS[dataQuality.status] : freshness.label;

  return (
    <section className="regime-tape desk-stage-2" style={{ borderLeftColor: theme.color }} aria-label="Market regime tape">
      <div>
        <div className="regime-kicker">
          <span style={{ color: theme.color, display: 'inline-flex' }}>{theme.icon}</span>
          <span>{current ? 'Scan Regime Classification' : 'Historical Scan Regime'}</span>
        </div>
        <div className="regime-value" style={{ color: theme.color }}>
          {regime.label || regime.regime}
        </div>
        <div className="regime-sub">
          {regime.confirmed ? (
            <span style={{ color: 'var(--green)', display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <ShieldCheck size={12} /> Rule confirmed
            </span>
          ) : (
            <span style={{ color: 'var(--amber)' }}>Confirmation pending</span>
          )}
          {' · '}
          <span style={{ color: current ? 'var(--text-muted)' : 'var(--amber)' }}>{snapshotNotice}</span>
        </div>
      </div>

      <div className="regime-metrics-strip">
        <div>
          <div className="regime-metric-label">Breadth</div>
          <div className="regime-metric-num">
            {breadthPct}%{' '}
            <span style={{ fontSize: '10px', color: (regime.breadth_delta || 0) >= 0 ? 'var(--green)' : 'var(--red)' }}>
              {(regime.breadth_delta || 0) >= 0 ? '+' : ''}{(regime.breadth_delta || 0).toFixed(2)}
            </span>
          </div>
        </div>
        <div>
          <div className="regime-metric-label">Strength</div>
          <div className="regime-metric-num">{confidence.text}</div>
          <div style={{ fontSize: '9px', color: 'var(--amber)', marginTop: '2px', fontFamily: 'var(--mono)' }}>{confidence.label}</div>
        </div>
        <div>
          <div className="regime-metric-label">ADX Med</div>
          <div className="regime-metric-num">{(regime.adx_median || 0).toFixed(1)}</div>
        </div>
        <div>
          <div className="regime-metric-label">ATR Ratio</div>
          <div className="regime-metric-num">{(regime.atr_ratio || 0).toFixed(2)}x</div>
        </div>
      </div>

      <div>
        <div className="regime-kicker">
          <span>{current ? 'Snapshot Strategy Guidance' : 'Historical Strategy Guidance'}</span>
        </div>
        <p className="regime-guidance-text">
          {regime.strategy_hint || 'Strategy guidance not reported.'}
        </p>
        <span className={`badge ${current && regime.is_tradeable ? 'badge-long' : 'badge-short'}`}>
          {!current ? 'FRESH SCAN REQUIRED' : regime.is_tradeable === false
            ? 'NO NEW POSITIONS IN THIS SCAN' : regime.is_tradeable === true
              ? 'SCAN RULES ALLOW ENTRIES' : 'ENTRY ELIGIBILITY NOT REPORTED'}
        </span>
      </div>
    </section>
  );
}
