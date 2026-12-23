# Phase 4 swing strategy comparison

[The frozen plan](swing-holdout-v1.json) reserves 5 October through 25 November 2026. The previous evaluation ended on 1 October. Both arms start flat with the same long-only swing rules, portfolio limits and modeled delivery costs. The variant changes breakout relative volume from 1.20× to 1.30×. The plan records the replay and strategy code hashes so that changes to the implementation block the comparison.

## Run the comparison

Run the local data audit with `python scripts/compare_swing_holdout.py`. To evaluate a trusted bundle, use `python scripts/compare_swing_holdout.py --bundle PATH`.

The [acceptance criteria](swing-holdout-v1-criteria.json) were recorded on 29 November 2026 before either arm was replayed on the holdout. They require **at least 100 closed trades per arm** and **no more than 5.0% maximum drawdown per arm**, measured from daily NAV after modeled costs. A sparse result is inconclusive even if the variant's net return is higher. The variant meets the review criteria when both arms clear the two limits and the variant's net return is positive and higher than the baseline. These are research screening criteria. Trades can cluster within sessions and market regimes, and one holdout cannot establish a persistent edge.

| CSV file in the bundle | Required columns | Coverage |
| --- | --- | --- |
| `membership.csv` | `session,ticker,published_at,ingested_at,source` | 500 unique Nifty 500 members per holdout session, from dated constituent records known by the session open |
| `prices.csv` | `session,ticker,published_at,ingested_at,source,Open,High,Low,Close,Volume` | Daily bars for all eligible stocks and `^NSEI`, including 200 prior benchmark sessions for indicator history. Include bars for stocks that leave the index during the holdout so an open position can still be valued and exited. |

Use IST session dates (`YYYY-MM-DD`) and timestamps with a UTC offset. Each row needs a source identifier that traces to the original record and evidence of when its vintage was received. Prices must be available by 23:59 IST on the session date. Use one consistently adjusted, point-in-time price series per symbol. A dated archive pulled today, a current constituent list, and a cache modification time do not by themselves establish historical ingestion. The runner checks the evidence fields and timing supplied by the bundle. The bundled exchange calendar checks trading dates and closing times for 2026.

The report under `artifacts/swing_holdout/v1/` shows net NAV return, maximum daily NAV drawdown and closed trades after modeled costs. Setups use the day's effective constituents. Next-session fills also require membership at the open. Removed constituents can still be carried or exited, and remaining positions are liquidated at the final close. The CLI exits with status `2` for blocked comparisons and still writes `report.md` and `report.json`.

## Local evidence

On the 1 October audit date, the original snapshot has 22 valid bars for 499 legacy-declared stocks. Adding cached rows for dates absent from the snapshot raises it to 333 of 499. The separate NSE archive recovery supplied benchmark and stock reports for all 36 holdout sessions. It still lacks dated constituent evidence and contemporaneous price receipts. The previous sample lost 1.30%. [Coverage audit](coverage-audit-2026-10-20.md) · [NSE archive recovery](market-data-capture.md) · [Prior comparison](swing-improvements-2026-10-02.md)
