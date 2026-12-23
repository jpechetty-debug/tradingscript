import React, { useState, useEffect, useCallback, useRef } from 'react';
import Header from './components/Header';
import RegimeBanner from './components/RegimeBanner';
import PortfolioTable from './components/PortfolioTable';
import CandidatesTable from './components/CandidatesTable';
import ScanDecisions, { ScanSummary } from './components/ScanDecisions';
import SectorRSGrid from './components/SectorRSGrid';
import TradeLogHistory from './components/TradeLogHistory';
import OverrideModal from './components/OverrideModal';
import KillswitchModal from './components/KillswitchModal';
import FactorAttributionModal from './components/FactorAttributionModal';
import OpeningChecks from './components/OpeningChecks';
import { Briefcase, Layers, PieChart, History, AlertCircle } from 'lucide-react';
import { streamSse } from './sse';
import EvidencePanel from './components/EvidencePanel';
import { AUTO_SCAN_MS, emptyScanState, fetchResource, openingWindowEnded, RECOMMENDATION_LABELS, requestScan } from './evidence';

const RESOURCE_URLS = { status: '/api/status', scan: '/api/scan', sectors: '/api/sectors', trades: '/api/trades?limit=100', audit: '/api/evidence', news: '/api/news' };

export default function App() {
  const [status, setStatus] = useState(null);
  const [scanData, setScanData] = useState(null);
  const [sectorsData, setSectorsData] = useState(null);
  const [tradesData, setTradesData] = useState(null);
  const [auditData, setAuditData] = useState(null);
  const [newsData, setNewsData] = useState(null);
  const [newsRefreshPending, setNewsRefreshPending] = useState(false);
  const [newsRefreshError, setNewsRefreshError] = useState(null);
  const [requests, setRequests] = useState({});
  const [now, setNow] = useState(Date.now);
  const controllers = useRef({});
  const requestEpoch = useRef(0);
  const [scanRequestPending, setScanRequestPending] = useState(false);
  const [scanRequestError, setScanRequestError] = useState(null);
  const [autoScan, setAutoScan] = useState(false);
  const [activeTab, setActiveTab] = useState('portfolio');
  const [isOverrideModalOpen, setIsOverrideModalOpen] = useState(false);
  const [isKillswitchModalOpen, setIsKillswitchModalOpen] = useState(false);
  const [selectedTickerFactors, setSelectedTickerFactors] = useState(null);
  const [isSseConnected, setIsSseConnected] = useState(false);
  const [errorToast, setErrorToast] = useState(null);

  // Store API Key in sessionStorage (defaults to local dev key on localhost/127.0.0.1)
  const [apiKey, setApiKey] = useState(() => {
    const saved = sessionStorage.getItem('sovereign_api_key');
    if (saved) return saved;
    if (typeof window !== 'undefined' && (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')) {
      return 'sovereign-dev-secret-key';
    }
    return '';
  });

  const handleApiKeyChange = (val) => {
    if (val !== apiKey) {
      requestEpoch.current += 1;
      Object.values(controllers.current).forEach(controller => controller.abort());
      controllers.current = {};
      setScanRequestPending(false);
      setScanRequestError(null);
      setAutoScan(false);
      setStatus(null);
      setScanData(null);
      setSectorsData(null);
      setTradesData(null);
      setAuditData(null);
      setNewsData(null);
      setNewsRefreshPending(false);
      setNewsRefreshError(null);
      setRequests({});
      setSelectedTickerFactors(null);
      setIsSseConnected(false);
    }
    setApiKey(val);
    sessionStorage.setItem('sovereign_api_key', val);
  };

  const showToast = useCallback((msg) => {
    setErrorToast(msg);
    setTimeout(() => setErrorToast(null), 5000);
  }, []);

  const getAuthHeaders = useCallback(() => {
    const keyToSend = apiKey || (typeof window !== 'undefined' && (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1') ? 'sovereign-dev-secret-key' : '');
    return keyToSend ? { 'X-API-Key': keyToSend } : {};
  }, [apiKey]);

  const refreshResource = useCallback(async (name) => {
    const epoch = requestEpoch.current;
    controllers.current[name]?.abort();
    const controller = new AbortController();
    controllers.current[name] = controller;
    const setters = { status: setStatus, scan: setScanData, sectors: setSectorsData, trades: setTradesData, audit: setAuditData, news: setNewsData };
    try {
      const data = await fetchResource(RESOURCE_URLS[name], getAuthHeaders(), controller.signal);
      if (controller.signal.aborted || epoch !== requestEpoch.current) return;
      setters[name](data);
      setRequests(prev => ({ ...prev, [name]: { error: null, lastSuccess: Date.now() } }));
    } catch (error) {
      if (controller.signal.aborted || epoch !== requestEpoch.current) return;
      setRequests(prev => ({ ...prev, [name]: { ...prev[name], error: error.message || 'Refresh failed' } }));
    } finally {
      if (controllers.current[name] === controller) delete controllers.current[name];
    }
  }, [getAuthHeaders]);

  const fetchStatus = useCallback(() => refreshResource('status'), [refreshResource]);
  const fetchScan = useCallback(() => refreshResource('scan'), [refreshResource]);
  const refreshAll = useCallback(async () => {
    // A completion event supersedes an in-flight poll instead of being skipped.
    // refreshResource aborts the older requests and ignores their late responses.
    await Promise.all(Object.keys(RESOURCE_URLS).map(refreshResource));
  }, [refreshResource]);

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 30000);
    return () => {
      clearInterval(timer);
      Object.values(controllers.current).forEach(controller => controller.abort());
    };
  }, []);

  // Initial load + interval polling fallback
  useEffect(() => {
    refreshAll();
    const interval = setInterval(refreshAll, 15000);
    return () => clearInterval(interval);
  }, [refreshAll]);

  // Real-Time Server-Sent Events (SSE) Stream
  useEffect(() => {
    let reconnectTimer = null;
    let controller = null;
    let stopped = false;

    const handleMessage = (rawMessage) => {
      if (stopped) return;
      try {
        const payload = JSON.parse(rawMessage);
        const { event, data } = payload;
        if (event === 'connected') {
          setIsSseConnected(true);
          if (data && typeof data.killswitch_active === 'boolean') {
            setStatus(prev => prev ? { ...prev, killswitch_active: data.killswitch_active } : prev);
          }
        } else if (event === 'scan_started') {
          setStatus(prev => prev ? { ...prev, is_scanning: true } : { is_scanning: true });
        } else if (event === 'scan_completed') {
          setStatus(prev => prev ? { ...prev, is_scanning: false } : { is_scanning: false });
          refreshAll();
          showToast(RECOMMENDATION_LABELS[data?.recommendation_state]
            || `Scan complete: ${data?.portfolio_count || 0} picks, ${data?.candidates_count || 0} candidates.`);
        } else if (event === 'scan_failed' || event === 'scan_cancelled') {
          setStatus(prev => prev ? { ...prev, is_scanning: false } : { is_scanning: false });
          refreshAll();
          showToast(`Scan stopped: ${data?.error || 'Unknown error'}`);
        } else if (event === 'killswitch_engaged') {
          setStatus(prev => prev ? { ...prev, killswitch_active: true } : { killswitch_active: true });
        } else if (event === 'killswitch_reset') {
          setStatus(prev => prev ? { ...prev, killswitch_active: false } : { killswitch_active: false });
        }
      } catch (err) {
        console.warn('SSE message parse error:', err);
      }
    };

    const connectSSE = async () => {
      controller = new AbortController();
      try {
        await streamSse('/api/events', {
          headers: getAuthHeaders(),
          signal: controller.signal,
          onMessage: handleMessage,
        });
      } catch (err) {
        if (err.name !== 'AbortError') console.warn('SSE connection error:', err);
      } finally {
        setIsSseConnected(false);
        if (!stopped) reconnectTimer = setTimeout(connectSSE, 5000);
      }
    };

    connectSSE();

    return () => {
      stopped = true;
      if (controller) controller.abort();
      if (reconnectTimer) clearTimeout(reconnectTimer);
    };
  }, [getAuthHeaders, refreshAll, showToast]);

  const handleRefreshNews = useCallback(async () => {
    if (newsRefreshPending) return;
    setNewsRefreshPending(true);
    setNewsRefreshError(null);
    try {
      const response = await fetch('/api/news/refresh', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
        body: JSON.stringify({ include_surveillance: true }),
      });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || `News refresh failed (${response.status})`);
      }
      const data = await response.json();
      setNewsData(data);
      showToast(`News check complete: ${data.summary?.review_count || 0} REVIEW, ${data.summary?.pass_count || 0} PASS.`);
    } catch (err) {
      setNewsRefreshError(err.message || 'News refresh failed');
    } finally {
      setNewsRefreshPending(false);
    }
  }, [getAuthHeaders, newsRefreshPending, showToast]);

  // Trigger scan handler
  const handleTriggerScan = useCallback(async () => {
    if (controllers.current.trigger) return;
    const epoch = requestEpoch.current;
    const controller = new AbortController();
    controllers.current.trigger = controller;
    setScanRequestPending(true);
    setScanRequestError(null);
    try {
      const data = await requestScan(getAuthHeaders(), controller.signal);
      if (controller.signal.aborted || epoch !== requestEpoch.current) return;
      setStatus(prev => ({ ...prev, is_scanning: true }));
      showToast(data.status === 'already_running' ? 'Scan is already in progress.' : 'Fresh scan requested. Waiting for completion.');
      refreshAll();
    } catch (e) {
      if (controller.signal.aborted || epoch !== requestEpoch.current) return;
      setScanRequestError(e.message || 'Scan request failed');
      showToast(`Scan request failed: ${e.message}`);
    } finally {
      if (controllers.current.trigger === controller) delete controllers.current.trigger;
      if (epoch === requestEpoch.current) setScanRequestPending(false);
    }
  }, [getAuthHeaders, refreshAll, showToast]);

  // Regime override handler
  const handleSaveOverride = async (regimeVal, keyVal) => {
    const res = await fetch('/api/regime/override', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-API-Key': keyVal,
      },
      body: JSON.stringify({ regime: regimeVal }),
    });

    if (res.status === 401) {
      throw new Error('Unauthorized: Invalid X-API-Key.');
    }
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Failed to apply regime override');
    }
    handleApiKeyChange(keyVal);
    if (keyVal === apiKey) {
      fetchStatus();
      fetchScan();
    }
  };

  // Emergency Killswitch handler
  const handleToggleKillswitch = async (shouldKill, keyVal) => {
    const endpoint = shouldKill ? '/api/killswitch' : '/api/killswitch/reset';
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'X-API-Key': keyVal,
      },
    });

    if (res.status === 401) {
      throw new Error('Unauthorized: Invalid X-API-Key.');
    }
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Failed to update killswitch state');
    }
    handleApiKeyChange(keyVal);
    if (keyVal === apiKey) fetchStatus();
  };

  const isScanning = Boolean(status?.is_scanning || scanRequestPending);
  const isKilled = Boolean(status?.killswitch_active);
  const showRecommendations = !requests.scan?.error
    && ['PICKS_AVAILABLE', 'PARTIAL_COVERAGE', 'NO_SETUP', 'NO_ACTIVE_PICKS'].includes(scanData?.recommendation_state);
  const portfolio = showRecommendations ? (scanData?.portfolio || []).filter(row => !openingWindowEnded(row.opening_check, now)) : [];
  const candidates = showRecommendations ? (scanData?.candidates || []).filter(row => !openingWindowEnded(row.opening_check, now)) : [];
  const inspectedTicker = selectedTickerFactors
    && [...portfolio, ...candidates].find(row => row.ticker === selectedTickerFactors.ticker);

  useEffect(() => {
    if (selectedTickerFactors && !inspectedTicker) setSelectedTickerFactors(null);
  }, [selectedTickerFactors, inspectedTicker]);

  const nextExpiry = Math.min(...portfolio.map(row => Date.parse(row.opening_check?.expires_at)).filter(Number.isFinite));
  useEffect(() => {
    if (!Number.isFinite(nextExpiry)) return;
    const timer = setTimeout(() => setNow(Date.now()), Math.max(0, nextExpiry - Date.now()));
    return () => clearTimeout(timer);
  }, [nextExpiry]);

  useEffect(() => {
    if (!autoScan || isScanning || isKilled) return;
    const timer = setInterval(handleTriggerScan, AUTO_SCAN_MS);
    return () => clearInterval(timer);
  }, [autoScan, isScanning, isKilled, handleTriggerScan]);

  return (
    <div className="dashboard-container">
      {/* Toast Alert */}
      {errorToast && (
        <div style={{
          position: 'fixed',
          top: '24px',
          right: '24px',
          background: 'var(--surface)',
          border: '1px solid var(--red-border)',
          color: 'var(--red)',
          padding: '12px 18px',
          borderRadius: 'var(--radius-sm)',
          boxShadow: '0 10px 30px rgba(0,0,0,0.5)',
          display: 'flex',
          alignItems: 'center',
          gap: '10px',
          zIndex: 11000,
          fontFamily: 'var(--mono)',
          fontSize: '12px'
        }}>
          <AlertCircle size={16} />
          <span>{errorToast}</span>
        </div>
      )}

      {/* Main Header */}
      <Header
        status={status}
        isScanning={isScanning}
        isKilled={isKilled}
        isSseConnected={isSseConnected}
        onTriggerScan={handleTriggerScan}
        onOpenOverrideModal={() => setIsOverrideModalOpen(true)}
        onOpenKillswitchModal={() => setIsKillswitchModalOpen(true)}
        apiKey={apiKey}
        setApiKey={handleApiKeyChange}
      />

      {/* Market Regime Tape — Compact High-Contrast Strip */}
      <RegimeBanner regime={scanData?.regime || scanData?.regime_info}
        scanTime={scanData?.last_scan_time} scanError={scanData?.scan_error}
        dataQuality={scanData?.data_quality} recommendationState={scanData?.recommendation_state}
        requestError={requests.scan?.error} isScanning={isScanning} now={now} />

      {/* Picks-First Underlined Command Tabs */}
      <nav className="command-tabs desk-stage-3" aria-label="Scanner sections">
        <button
          type="button"
          onClick={() => setActiveTab('portfolio')}
          className={`command-tab ${activeTab === 'portfolio' ? 'active' : ''}`}
        >
          <Briefcase size={13} />
          <span>Portfolio Picks</span>
          <span className="command-tab-count">{portfolio.length}</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('candidates')}
          className={`command-tab ${activeTab === 'candidates' ? 'active' : ''}`}
        >
          <Layers size={13} />
          <span>Candidates</span>
          <span className="command-tab-count">{candidates.length}</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('decisions')}
          className={`command-tab ${activeTab === 'decisions' ? 'active' : ''}`}
        >
          <span>Scan Decisions</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('sectors')}
          className={`command-tab ${activeTab === 'sectors' ? 'active' : ''}`}
        >
          <PieChart size={13} />
          <span>Sector Momentum</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('trades')}
          className={`command-tab ${activeTab === 'trades' ? 'active' : ''}`}
        >
          <History size={13} />
          <span>Trade Log</span>
          <span className="command-tab-count">{tradesData?.count || 0}</span>
        </button>
      </nav>

      {/* Active Tab View — Above the Fold */}
      <main id="dashboard-tab-content" className="desk-stage-3">
        {activeTab === 'portfolio' && (
          <>
            <OpeningChecks checks={requests.scan?.error ? [] : scanData?.opening_checks} now={now} />
            <PortfolioTable
              emptyState={emptyScanState('portfolio', scanData, requests.scan, now)}
              portfolio={portfolio}
              onInspectFactors={(item) => setSelectedTickerFactors(item)}
            />
          </>
        )}
        {activeTab === 'candidates' && (
          <CandidatesTable 
            emptyState={emptyScanState('candidates', scanData, requests.scan, now)}
            candidates={candidates}
            onInspectFactors={(item) => setSelectedTickerFactors(item)}
          />
        )}
        {activeTab === 'sectors' && (
          <SectorRSGrid sectorsData={sectorsData} />
        )}
        {activeTab === 'decisions' && <ScanDecisions report={scanData?.decision_report} />}
        {activeTab === 'trades' && (
          <TradeLogHistory tradesData={tradesData} />
        )}
      </main>

      {/* Collapsible 5-Column Evidence, Research & News Dock */}
      <EvidencePanel scan={scanData} audit={auditData} news={newsData} requests={requests} now={now}
        isScanning={isScanning} isKilled={isKilled} onRescan={handleTriggerScan}
        onRefreshNews={handleRefreshNews} isRefreshingNews={newsRefreshPending} newsError={newsRefreshError}
        scanRequestError={scanRequestError} autoScan={autoScan} onAutoScanChange={setAutoScan} />

      <ScanSummary scan={scanData} refreshError={requests.scan?.error} onInspect={() => setActiveTab('decisions')} />

      {/* Regime Override Modal */}
      <OverrideModal
        isOpen={isOverrideModalOpen}
        onClose={() => setIsOverrideModalOpen(false)}
        currentOverride={status?.regime_override}
        onSaveOverride={handleSaveOverride}
        apiKey={apiKey}
      />

      {/* Emergency Circuit Breaker (Killswitch) Modal */}
      <KillswitchModal
        isOpen={isKillswitchModalOpen}
        onClose={() => setIsKillswitchModalOpen(false)}
        isKilled={isKilled}
        onToggleKillswitch={handleToggleKillswitch}
        apiKey={apiKey}
      />

      {/* 7-Factor Signal Attribution Modal */}
      <FactorAttributionModal
        isOpen={Boolean(inspectedTicker)}
        onClose={() => setSelectedTickerFactors(null)}
        tickerData={inspectedTicker}
      />
    </div>
  );
}
