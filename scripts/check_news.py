"""Advisory CLI to inspect NSE filings, Google News India headlines, and ASM/GSM surveillance."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.news_review import run_news_review
from core.runtime_paths import RuntimePaths
from core.snapshots import write_json_atomic


def _tickers_from_latest_scan(paths: RuntimePaths) -> list[str]:
    target = paths.state_dir / "latest_scan.json"
    if not target.exists():
        return []
    data = json.loads(target.read_text(encoding="utf-8"))
    tickers: list[str] = []
    for section in ("portfolio", "candidates"):
        rows = data.get(section) or []
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and row.get("ticker"):
                    tickers.append(str(row["ticker"]))
    return list(dict.fromkeys(tickers))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Advisory NSE filings, news, and surveillance review.")
    parser.add_argument("--tickers", help="Comma-separated NSE tickers (defaults to latest scan picks).")
    parser.add_argument("--asof", help="Timezone-aware ISO timestamp for replay-safe cutoff (no post-asof leakage).")
    parser.add_argument("--max-stocks", type=int, default=15, help="Maximum symbols to inspect (default: 15).")
    parser.add_argument("--no-surveillance", action="store_true", help="Skip live ASM/GSM surveillance refresh.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON report.")
    parser.add_argument("--out", type=Path, help="Optional output JSON path.")
    args = parser.parse_args(argv)

    paths = RuntimePaths.discover()
    if args.tickers:
        tickers = [item.strip() for item in args.tickers.split(",") if item.strip()]
    else:
        tickers = _tickers_from_latest_scan(paths)
    if not tickers:
        print("No tickers supplied and no picks found in state/latest_scan.json.", file=sys.stderr)
        return 1

    asof: datetime | None = None
    if args.asof:
        asof = datetime.fromisoformat(args.asof.replace("Z", "+00:00"))
        if asof.tzinfo is None:
            print("--asof must be a timezone-aware ISO timestamp (e.g. 2026-12-01T15:30:00+05:30).", file=sys.stderr)
            return 2

    report = run_news_review(
        tickers,
        paths=paths,
        asof=asof,
        include_surveillance=not args.no_surveillance,
        max_stocks=args.max_stocks,
        persist=True,
    )
    if args.out:
        write_json_atomic(args.out, report)

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        summary = report["summary"]
        print(
            f"Advisory news review ({report['mode']}): {summary['checked']} checked | "
            f"{summary['review_count']} REVIEW | {summary['pass_count']} PASS | "
            f"surveillance flagged={summary['surveillance_flagged']} unverified={summary['surveillance_unverified']}"
        )
        for item in report["tickers"]:
            surv = item["surveillance"]["status"]
            print(f"  {item['ticker']:<15} {item['verdict']:<6} surv={surv:<11} {item['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
