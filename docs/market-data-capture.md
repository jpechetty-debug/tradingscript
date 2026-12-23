# NSE market data capture

The capture task saves the official Nifty 500 constituent file before the NSE open. After the close it saves the NSE equity bhavcopy and the index report containing Nifty 50 OHLCV (`^NSEI`). It records the source URL, the actual receipt time in IST, the file hash and the source's `Last-Modified` header when available. Each file's raw bytes are retained in `state/market_capture.sqlite3`. [Nifty 500 constituents](https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-500) · [NSE daily reports](https://www.nseindia.com/all-reports)

## Forward collection

The [forward window](market-data-forward-window.json) runs from **27 November through 31 December 2026**, covering 24 NSE trading sessions. Its coverage report is under `artifacts/market_data_capture/2026-11-27_2026-12-31/`. Windows Task Scheduler runs pre-open and evening retries under the signed-in user. The last evening checks run at 23:30 and 23:50 IST because the official index archive usually becomes available late in the evening. A powered-on computer, a signed-in Windows session and connectivity are needed at capture time. The current exchange calendar covers 2026.

The scheduled command also advances simulated paper outcomes from captured stock candles and refreshes the daily report. [Paper outcome rules](paper-trading-ledger.md#automatic-next-open-paper-outcomes)

`coverage.json` shows whether each component arrived in its decision window. `missing_stock_bars.csv` shows each missing or invalid member candle by session, NSE symbol, series and ISIN, once the session has closed. When membership is missing, the report leaves constituent-level coverage unknown for that day. A complete session requires the observed pre-open membership, same-day benchmark and stock reports, and a valid bar for each tradable constituent. Temporary demerger instruments with NSE dummy IDs remain in the membership record and are listed separately from missing stock bars. [NSE Indices methodology](https://www.niftyindices.com/Methodology/Method_NIFTY_Equity_Indices.pdf)

Use these commands from the project root.

```powershell
# Install or refresh Windows Task Scheduler registration.
.\scripts\install_market_capture_task.ps1

# Capture what is due now or refresh the forward coverage report.
python scripts/capture_market_data.py run-due
python scripts/capture_market_data.py audit

# Backfill date-specific archives without changing their receipt dates.
python scripts/capture_market_data.py backfill --start 2026-10-05 --end 2026-11-25

# Export normalized candles and available membership with provenance columns.
python scripts/capture_market_data.py export --start 2026-10-05 --end 2026-11-25
```

## October–November recovery

NSE's dated archives supplied all 36 Nifty 50 bars and all 36 equity bhavcopies from 5 October through 25 November. The normalized stock export contains 133,292 valid cash-market instrument rows. The September and October monthly weightage archives lacked a Nifty 500 constituent report. Historical constituent coverage remains unknown, and archival receipts retain their November 26 timestamps. [NSE Indices monthly reports](https://niftyindices.com/reports/monthly-reports) · [NSE Indices historical constituent data](https://www.niftyindices.com/offerings/data-subscription)

The exports contain exchange prices as recorded, without corporate-action adjustment. The [frozen replay](swing-holdout.md) also requires suitable warm-up history and a point-in-time bundle. Its research comparison remains gated on those inputs.
