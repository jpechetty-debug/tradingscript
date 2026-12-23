import React, { useState } from 'react';

const STAGES = {
  data_quality: 'Data quality',
  liquidity: 'Liquidity',
  regime: 'Regime & entry',
  scoring: 'Scoring',
  portfolio: 'Portfolio',
};
const OUTCOMES = {
  selected: 'Selected',
  excluded: 'Excluded',
  watchlist: 'Watchlist',
  unavailable: 'Unreported',
};

export function DecisionReason({ decision }) {
  if (!decision) return null;
  return (
    <span className={`decision-reason decision-${decision.outcome}`}>
      <strong>{OUTCOMES[decision.outcome]} · </strong>{decision.reason}
    </span>
  );
}

export function ScanSummary({ scan, refreshError, onInspect }) {
  const report = scan?.decision_report;
  if (!report) return null;
  const previous = scan.is_scanning || scan.scan_error || refreshError;
  const watchlist = report.symbols.filter(row => row.outcome === 'watchlist').length;
  return (
    <section className="card scan-summary" aria-labelledby="scan-summary-title">
      <div className="decision-heading">
        <div>
          <h2 id="scan-summary-title">Scan summary</h2>
          <p className="evidence-detail">{report.universe} symbols · {watchlist} watchlist{previous ? ' · Previous scan' : ''}</p>
        </div>
        <a className="btn" href="#dashboard-tab-content" onClick={onInspect}>View symbol decisions</a>
      </div>
      <dl className="scan-gates">
        {Object.entries(STAGES).map(([key, name]) => {
          const { passed, checked, bypassed } = report.stages[key];
          return (
            <div key={key}>
              <dt>{name}</dt>
              <dd className="mono">{checked ? `${passed} / ${checked}` : '0 checked'}</dd>
              {bypassed > 0 && <span>{bypassed} bypassed</span>}
            </div>
          );
        })}
      </dl>
      <p className="evidence-detail">Passed / checked. Early exits can leave later checks unevaluated. Watchlist results are excluded from scoring passes.</p>
    </section>
  );
}

export default function ScanDecisions({ report }) {
  const [search, setSearch] = useState('');
  const [outcome, setOutcome] = useState('');
  if (!report) return (
    <section className="card">
      <h2>Symbol decisions</h2>
      <p className="evidence-detail">Run a fresh scan to capture gate counts and explanations.</p>
    </section>
  );

  const query = search.trim().toUpperCase().replace(/\.NS$/, '');
  const matches = report.symbols.filter(row => row.ticker.includes(query) && (!outcome || outcome === row.outcome));
  return (
    <section className="card" aria-labelledby="scan-decisions-title">
      <div className="decision-heading">
        <div>
          <h2 id="scan-decisions-title">Symbol decisions</h2>
          <p className="evidence-detail">{matches.length} of {report.universe} symbols</p>
        </div>
        <div className="decision-filters">
          <label>Find symbol <input type="search" value={search} onChange={event => setSearch(event.target.value)} /></label>
          <label>Outcome <select value={outcome} onChange={event => setOutcome(event.target.value)}>
            <option value="">All outcomes</option>
            {Object.entries(OUTCOMES).map(([key, label]) => <option value={key} key={key}>{label}</option>)}
          </select></label>
        </div>
      </div>
      {matches.length ? <div className="table-container">
        <table className="decision-table">
          <thead><tr><th scope="col">Symbol</th><th scope="col">Outcome</th>
            <th scope="col">Deciding check</th><th scope="col">Reason</th></tr></thead>
          <tbody>{matches.map(row => (
            <tr key={row.ticker}>
              <th scope="row">{row.ticker}</th>
              <td className={`decision-${row.outcome}`}>{OUTCOMES[row.outcome]}</td>
              <td>{STAGES[row.stage] || 'Unavailable'}</td>
              <td>{row.reason}</td>
            </tr>
          ))}</tbody>
        </table>
      </div> : <p className="evidence-detail">No symbols match these filters.</p>}
    </section>
  );
}
