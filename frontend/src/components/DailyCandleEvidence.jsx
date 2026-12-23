import React from 'react';

const SOURCE_LABELS = { fyers: 'Fyers', yfinance: 'Yahoo Finance', yfinance_cache: 'Yahoo Finance cache' };
const STATUS_LABELS = { STALE: 'Stale', MISSING: 'Unavailable', UNUSABLE: 'Unusable', UNKNOWN: 'Unverified' };
const timeInIST = new Intl.DateTimeFormat('en-IN', {
  timeZone: 'Asia/Kolkata', day: 'numeric', month: 'short', year: 'numeric',
  hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
});

export default function DailyCandleEvidence({ candle, label = 'Daily candle' }) {
  const status = candle?.status && STATUS_LABELS[candle.status];
  return (
    <span className={`daily-candle-evidence${status ? ' daily-candle-warning' : ''}`}>
      {label} · {candle?.completed_at ? (
        <time dateTime={candle.completed_at}>{timeInIST.format(new Date(candle.completed_at))} IST</time>
      ) : candle?.session || 'Completion unavailable'}
      {candle && ` · ${SOURCE_LABELS[candle.source] || 'Source unavailable'}`}
      {status && ` · ${status}`}
    </span>
  );
}
