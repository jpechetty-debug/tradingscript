import React from 'react';
import { Activity, Play, RefreshCw, ShieldAlert, AlertOctagon, Zap, Radio } from 'lucide-react';

export default function Header({
  status,
  isScanning,
  isKilled,
  isSseConnected,
  onTriggerScan,
  onOpenOverrideModal,
  onOpenKillswitchModal,
  apiKey,
  setApiKey,
}) {
  const ledClass = isKilled ? 'status-led killed' : isScanning ? 'status-led scanning' : 'status-led';

  return (
    <header className="command-header desk-stage-1">
      <div className="command-brand">
        <div className="command-kicker">
          <span className={ledClass} />
          <span>SOVEREIGN // NSE v{status?.version || '14.6'}{isKilled ? ' · [EMERGENCY HALT]' : ''}</span>
        </div>
        <h1 className="command-title">
          Market <span>Command Desk</span>
        </h1>
      </div>

      <div className="command-controls">
        <div className={`metric-pill ${isSseConnected ? 'green' : 'amber'}`}>
          <Radio size={11} />
          <span>{isSseConnected ? 'EVENT STREAM CONNECTED' : 'EVENT STREAM OFFLINE'}</span>
        </div>

        <div className="metric-pill cyan">
          <Activity size={11} />
          <span>{status?.session || 'UNKNOWN'}</span>
        </div>

        <div className={`metric-pill ${typeof status?.regime_locked !== 'boolean' || status.regime_locked ? 'amber' : 'green'}`}>
          <Zap size={11} />
          <span>{typeof status?.regime_locked !== 'boolean' ? 'REGIME STATUS UNKNOWN' : status.regime_locked ? 'REGIME LOCKED (NOISE WINDOW)' : 'REGIME UNLOCKED'}</span>
        </div>

        {status?.regime_override && (
          <div className="metric-pill red">
            <ShieldAlert size={11} />
            <span>OVERRIDE: {status.regime_override}</span>
          </div>
        )}

        <input
          className="command-key-input"
          type="password"
          placeholder="X-API-Key"
          value={apiKey}
          onChange={(e) => setApiKey(e.target.value)}
          title="API Key for scans, overrides, and kill-switch"
        />

        <button className="btn primary" onClick={onTriggerScan} disabled={isScanning || isKilled}>
          {isScanning ? (
            <>
              <RefreshCw size={13} style={{ animation: 'spin 1s linear infinite' }} />
              <span>Scanning…</span>
            </>
          ) : (
            <>
              <Play size={13} />
              <span>Trigger Scan</span>
            </>
          )}
        </button>

        <button className="btn" onClick={onOpenOverrideModal} disabled={isKilled}>
          <ShieldAlert size={13} />
          <span>Override</span>
        </button>

        <button
          className={`btn ${isKilled ? 'kill-active' : 'danger'}`}
          onClick={onOpenKillswitchModal}
          title={isKilled ? 'Click to reset kill-switch' : 'Click to trigger emergency circuit breaker'}
        >
          <AlertOctagon size={13} />
          <span>{isKilled ? 'RESET HALT' : 'Kill-Switch'}</span>
        </button>
      </div>
    </header>
  );
}
