import React from 'react';
import { openingWindowEnded } from '../evidence';

const rupees = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR' });
const marketTime = new Intl.DateTimeFormat('en-IN', {
  timeZone: 'Asia/Kolkata', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
});
const status = {
  WAITING_FOR_OPEN: 'Waiting for NSE open',
  AWAITING_OPEN_PRICE: 'Opening price pending',
  OPEN_IN_RANGE: 'Open in range',
  EXPIRED: 'Expired',
  PLAN_UNAVAILABLE: 'Entry plan unavailable',
};
const reason = {
  OPEN_ABOVE_RANGE: 'Opened above the entry range.',
  OPEN_BELOW_RANGE: 'Opened below the entry range.',
  OPEN_PRICE_UNAVAILABLE: 'A valid opening price did not arrive before expiry.',
  OPEN_WINDOW_ENDED: 'The opening window ended.',
  OFFICIAL_OPEN_AFTER_EXPIRY: 'The official opening price arrived after expiry.',
  ENTRY_PLAN_UNAVAILABLE: 'The selected signal lacks a verified bounded entry plan.',
  SCAN_NOT_PROSPECTIVE_OR_UNVERIFIED: 'The scan did not select this plan before the open with verified session data.',
};

function price(value) {
  return typeof value === 'number' && Number.isFinite(value) ? rupees.format(value) : '—';
}

export default function OpeningChecks({ checks = [], now = Date.now() }) {
  if (!checks.length) return null;
  return (
    <section className="card" aria-label="Swing opening checks">
      <h2>Swing opening checks</h2>
      <div className="table-container">
        <table>
          <thead>
            <tr><th>Ticker</th><th>Entry range</th><th>Stop</th><th>Target</th><th>Expiry</th><th>Actual open</th><th>Opening status</th></tr>
          </thead>
          <tbody>
            {checks.map(check => {
              const expiry = Date.parse(check.expires_at || '');
              const expired = openingWindowEnded(check, now);
              const currentState = expired ? 'EXPIRED' : check.state;
              const currentReason = expired ? 'OPEN_WINDOW_ENDED' : check.reason;
              const range = check.entry_min != null && check.entry_max != null
                ? [price(check.entry_min), price(check.entry_max)].join(' – ') : '—';
              return (
                <tr key={check.signal_event_id || [check.ticker, check.strategy_version].join('/')}>
                  <td className="mono">{check.ticker}</td><td>{range}</td><td>{price(check.stop)}</td><td>{price(check.target)}</td>
                  <td>{Number.isFinite(expiry) ? <time dateTime={check.expires_at}>{marketTime.format(expiry)} IST</time> : '—'}</td>
                  <td>
                    {price(check.opening_price)}
                    {check.price_source && <p className="evidence-detail">{check.price_source === 'FYERS_QUOTES' ? 'FYERS' : 'NSE cash report'}</p>}
                    {check.official_open_discrepancy && <p className="evidence-detail">Official open {price(check.official_opening_price)}</p>}
                  </td>
                  <td>
                    <strong className={currentState === 'OPEN_IN_RANGE' ? 'cyan' : 'amber'}>{status[currentState] || 'Unavailable'}</strong>
                    {reason[currentReason] && <p className="evidence-detail">{reason[currentReason]}</p>}
                    {check.paper_release?.state === 'PAPER_ONLY' &&
                      <p className="evidence-detail">Paper only · {check.paper_release.qualified_closed_trades} of {check.paper_release.minimum_closed_trades} required closed trades under these rules</p>}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
