import React from 'react';
import { PieChart, TrendingUp, TrendingDown } from 'lucide-react';

export default function SectorRSGrid({ sectorsData }) {
  if (!sectorsData || !sectorsData.sectors) {
    return (
      <div className="card" style={{ textAlign: 'center', padding: '40px 20px' }}>
        <PieChart size={32} style={{ color: 'var(--text-faint)', marginBottom: '12px' }} />
        <h3 style={{ fontSize: '16px', color: 'var(--text-muted)' }}>Loading Sector Allocations...</h3>
      </div>
    );
  }

  const { sectors, last_sector_rs = {} } = sectorsData;
  const sectorEntries = Object.keys(sectors).map(sec => ({
    name: sec,
    tickers: sectors[sec],
    rs: Number.isFinite(last_sector_rs[sec]) ? last_sector_rs[sec] : 0,
  })).sort((a, b) => b.rs - a.rs);
  const maxAbs = Math.max(1, ...sectorEntries.map(s => Math.abs(s.rs)));

  return (
    <div className="card" style={{ padding: 0 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '16px 20px', flexWrap: 'wrap', gap: '12px' }}>
        <div>
          <h2 style={{ fontSize: '16px', fontWeight: '700', color: 'var(--text-main)', textTransform: 'uppercase', letterSpacing: '-0.02em' }}>
            Sector Relative Strength (RS)
          </h2>
          <p style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px', fontFamily: 'var(--mono)' }}>
            Dispersion vs Nifty 50 benchmark · centered at 0.00%
          </p>
        </div>
        <span className="metric-pill cyan">
          {sectorEntries.length} SECTORS TRACKED
        </span>
      </div>

      <div className="sector-grid">
        {sectorEntries.map((sec, idx) => {
          const isPositive = sec.rs >= 0;
          const pct = Math.min(50, (Math.abs(sec.rs) / maxAbs) * 50);
          return (
            <div key={sec.name} className="sector-tile">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="mono" style={{ fontSize: '10px', color: 'var(--text-faint)', letterSpacing: '0.08em' }}>
                  {String(idx + 1).padStart(2, '0')}
                </span>
                <span className={`badge ${isPositive ? 'badge-long' : 'badge-short'}`}>
                  {isPositive ? <TrendingUp size={11} /> : <TrendingDown size={11} />}
                  {' '}{`${sec.rs > 0 ? '+' : ''}${sec.rs.toFixed(2)}%`}
                </span>
              </div>

              <div>
                <h4 style={{ fontSize: '15px', fontWeight: '700', color: 'var(--text-main)', letterSpacing: '-0.01em' }}>
                  {sec.name}
                </h4>
                <div className="mono" style={{ fontSize: '10px', color: 'var(--text-faint)', marginTop: '2px' }}>
                  {sec.tickers.length} tickers in coverage
                </div>
              </div>

              <div className="rs-meter" aria-hidden="true">
                <span className="rs-meter-mid" />
                <span
                  className="rs-meter-fill"
                  style={{
                    left: isPositive ? '50%' : `${50 - pct}%`,
                    width: `${pct}%`,
                    background: isPositive ? 'var(--green)' : 'var(--red)',
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
