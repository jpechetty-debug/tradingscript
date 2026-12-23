export interface Setup {
  setup_id: string;
  symbol: string;
  instrument_id: string;
  sector: string;
  bias: string;
  current_state: string;
  entry_low: string;
  entry_high: string;
  target_1: string;
  target_2: string;
  stop_loss: string;
  worst_modeled_entry: string;
  modeled_stop_exit: string;
  rule_evidence: Record<string, string | number | null>;
}
export interface Bar {
  instrument_id: string;
  tf: string;
  bar_end_utc: string;
  open: string;
  high: string;
  low: string;
  close: string;
}
export interface LedgerEvent {
  ordinal: number;
  event_type: string;
  exchange_ts_utc: string;
  business_key: string;
  payload: Record<string, unknown>;
}
export interface Audit {
  revision: number;
  published_count: number;
  resolved_count: number;
  unresolved_count: number;
  gross_pnl_total: string;
  net_pnl_total: string;
  fees_total: string;
  win_rate_pct: string | null;
  expectancy_r: string | null;
}
export interface Snapshot {
  run_id: string;
  dataset_name: string;
  trade_date_ist: string;
  session_phase: string;
  feed_health: string;
  clock_ist: string;
  replay_state: string;
  stream_cursor: number;
  setups: Setup[];
  bars: Bar[];
  prices: Record<string, string>;
  required_instruments: string[];
  nifty50: { ltp: string; ret_pct: string } | null;
  canonical: {
    fills: {
      business_key: string;
      leg_type: string;
      qty: number;
      fill_price: string;
      charged_fee: string;
      fee_breakdown: Record<string, string>;
    }[];
    events: LedgerEvent[];
    audit_summaries: Audit[];
    rejections: {
      business_key: string;
      instrument_id: string;
      reason_code: string;
      bar_end_utc: string;
    }[];
  };
}
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}
export async function api<T>(path: string, data?: unknown): Promise<T> {
  const res = await fetch(
    "/api/v1/" + path,
    data === undefined
      ? { cache: "no-store" }
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        },
  );
  if (!res.ok)
    throw new ApiError(
      res.status,
      (await res.json().catch(() => ({}))).detail ?? "Request failed",
    );
  return res.json();
}
export function clock(ts: string) {
  return new Date(ts).toLocaleTimeString("en-GB", {
    timeZone: "Asia/Kolkata",
    hour12: false,
  });
}
export function human(s: string) {
  return s.toLowerCase().replaceAll("_", " ");
}
