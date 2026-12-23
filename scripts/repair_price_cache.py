"""Inspect and repair placeholder bars / missing weekday gaps in a saved daily price snapshot pickle."""
from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path
import pickle
import re
import sys
from typing import Sequence

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.data_hygiene import drop_placeholder_bars, parse_any_bhavcopy_zip, repair_missing_daily_bars

_UDIFF_DATE_RE = re.compile(r"(\d{8})")
_LEGACY_DATE_RE = re.compile(r"cm(\d{2}[A-Za-z]{3}\d{4})bhav", re.I)


def _date_from_archive_name(path: Path) -> date | None:
    legacy = _LEGACY_DATE_RE.search(path.name)
    if legacy:
        return datetime.strptime(legacy.group(1), "%d%b%Y").date()
    udiff = _UDIFF_DATE_RE.search(path.name)
    if udiff:
        return datetime.strptime(udiff.group(1), "%Y%m%d").date()
    return None


def load_bhavcopy_archives(archive_dir: Path) -> dict[date, pd.DataFrame]:
    eod_by_date: dict[date, pd.DataFrame] = {}
    for zip_path in sorted(archive_dir.glob("*.zip")):
        day = _date_from_archive_name(zip_path)
        if day is None:
            continue
        try:
            frame, _fmt = parse_any_bhavcopy_zip(day, zip_path.read_bytes())
        except (OSError, ValueError):
            continue
        eod_by_date[day] = frame
    return eod_by_date


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strip Yahoo placeholders and repair missing NSE daily bars.")
    parser.add_argument("--snapshot", type=Path, required=True, help="Trusted local ticker->DataFrame pickle.")
    parser.add_argument("--archive-dir", type=Path, help="Directory containing UDiFF or legacy NSE bhavcopy ZIPs.")
    parser.add_argument("--out", type=Path, help="Destination pickle path for repaired snapshot.")
    parser.add_argument("--recent-days", type=int, default=10, help="Trailing window allowing end-of-span fills.")
    parser.add_argument("--dry-run", action="store_true", help="Report counts without writing output.")
    args = parser.parse_args(argv)

    with args.snapshot.open("rb") as stream:
        raw = pickle.load(stream)
    if not isinstance(raw, dict):
        print("Snapshot pickle must contain a dict mapping tickers to DataFrames.", file=sys.stderr)
        return 1

    eod_by_date = load_bhavcopy_archives(args.archive_dir) if args.archive_dir else {}
    repaired: dict[str, pd.DataFrame] = {}
    dropped_total = 0
    filled_total = 0

    for ticker, frame in raw.items():
        if not isinstance(frame, pd.DataFrame):
            continue
        if eod_by_date:
            updated = repair_missing_daily_bars(frame, str(ticker), eod_by_date, recent_days=args.recent_days)
        else:
            updated = drop_placeholder_bars(frame)
        dropped_total += len(updated.attrs.get("dropped_placeholder_bars") or ())
        filled_total += len(updated.attrs.get("filled_bars") or ()) - len(frame.attrs.get("filled_bars") or ())
        repaired[str(ticker)] = updated

    print(
        f"Processed {len(repaired)} symbols | archives={len(eod_by_date)} | "
        f"placeholders_dropped={dropped_total} | bars_filled={filled_total}"
    )
    if not args.dry_run and args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        with tmp.open("wb") as stream:
            pickle.dump(repaired, stream)
        tmp.replace(args.out)
        print(f"Wrote repaired snapshot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
