"""Market-data hygiene helpers: placeholder stripping, bhavcopy gap repair, and NSE tick rounding.

Selected logic adapted under the MIT License from niftytrader36/india-swing-trader v0.1.1
(commit 8c9424809c52d60ae8cef52c4a5f1ed2bf499e64). See third_party/india_swing_trader/LICENSE.
"""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from io import BytesIO
from typing import Any, Collection, Literal, Mapping
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

OHLCV_COLS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")
EQ_SERIES: tuple[str, ...] = ("EQ", "BE", "BZ", "SM", "ST")
MAX_ARCHIVE_BYTES = 8_000_000
MAX_CSV_BYTES = 15_000_000
_MIN_OHLC = ("Open", "High", "Low", "Close")
_UDIFF_REQUIRED = frozenset({
    "TradDt", "Sgmt", "Src", "FinInstrmTp", "TckrSymb", "SctySrs",
    "OpnPric", "HghPric", "LwPric", "ClsPric", "TtlTradgVol", "PrvsClsgPric",
})
_LEGACY_REQUIRED = frozenset({
    "SYMBOL", "SERIES", "OPEN", "HIGH", "LOW", "CLOSE", "TOTTRDQTY", "PREVCLOSE",
})
_ROUND_MODES = {
    "down": ROUND_FLOOR,
    "up": ROUND_CEILING,
    "nearest": ROUND_HALF_UP,
}


def _iso_dates(index: pd.Index) -> list[str]:
    if isinstance(index, pd.DatetimeIndex):
        return [ts.date().isoformat() for ts in index]
    result: list[str] = []
    for item in index:
        text = str(item)
        result.append(text[:10] if len(text) >= 10 else text)
    return result


def drop_placeholder_bars(
    df: pd.DataFrame,
    *,
    protected_dates: Collection[str] | None = None,
) -> pd.DataFrame:
    """Drop flat zero-volume Yahoo placeholder candles while preserving exchange-filled rows.

    A placeholder row has ``Volume == 0`` and ``Open == High == Low == Close`` (all finite)
    and is not present in ``protected_dates`` or ``df.attrs['filled_bars']`` /
    ``df.attrs['filled_dates']``.
    """
    if df.empty or not all(col in df.columns for col in OHLCV_COLS):
        return df

    protected: set[str] = set(protected_dates or ())
    filled_bars = df.attrs.get("filled_bars")
    if isinstance(filled_bars, Mapping):
        protected.update(str(k)[:10] for k in filled_bars.keys())
    filled_dates = df.attrs.get("filled_dates")
    if isinstance(filled_dates, (list, tuple, set, frozenset)):
        protected.update(str(k)[:10] for k in filled_dates)

    ohlcv = df.loc[:, list(OHLCV_COLS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(ohlcv).all(axis=1)
    flat = (
        (ohlcv[:, 0] == ohlcv[:, 1])
        & (ohlcv[:, 1] == ohlcv[:, 2])
        & (ohlcv[:, 2] == ohlcv[:, 3])
    )
    is_placeholder = finite & (ohlcv[:, 4] == 0.0) & flat

    if not bool(is_placeholder.any()):
        return df

    dates = _iso_dates(df.index)
    if protected:
        protected_mask = np.array([d in protected for d in dates], dtype=bool)
        is_placeholder = is_placeholder & ~protected_mask

    if not bool(is_placeholder.any()):
        return df

    kept = df.loc[~is_placeholder].copy()
    kept.attrs = dict(df.attrs)
    dropped_dates = [d for d, drop in zip(dates, is_placeholder) if bool(drop)]
    prior = list(kept.attrs.get("dropped_placeholder_bars") or ())
    kept.attrs["dropped_placeholder_bars"] = sorted(set(prior) | set(dropped_dates))
    return kept


def _read_single_csv_from_zip(payload: bytes) -> pd.DataFrame:
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("Bhavcopy archive exceeds the supported size limit")
    try:
        with ZipFile(BytesIO(payload)) as archive:
            csv_entries = [item for item in archive.infolist() if item.filename.lower().endswith(".csv")]
            if len(csv_entries) != 1 or csv_entries[0].file_size > MAX_CSV_BYTES:
                raise ValueError("Unexpected NSE equity bhavcopy archive contents")
            raw_csv = archive.read(csv_entries[0])
    except BadZipFile as exc:
        raise ValueError("Invalid NSE bhavcopy zip archive") from exc
    frame = pd.read_csv(BytesIO(raw_csv), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    if frame.empty:
        raise ValueError("NSE bhavcopy CSV is empty")
    return frame


def _normalize_eod_rows(rows: pd.DataFrame) -> pd.DataFrame:
    cols = ["Open", "High", "Low", "Close", "Volume", "PrevClose"]
    frame = rows.copy()
    for col in cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    ohlcv = frame.loc[:, list(OHLCV_COLS)].to_numpy(dtype=float)
    valid = np.isfinite(ohlcv).all(axis=1)
    valid &= (ohlcv[:, :4] > 0).all(axis=1)
    valid &= ohlcv[:, 4] >= 0
    valid &= ohlcv[:, 1] >= np.maximum.reduce([ohlcv[:, 0], ohlcv[:, 2], ohlcv[:, 3]])
    valid &= ohlcv[:, 2] <= np.minimum.reduce([ohlcv[:, 0], ohlcv[:, 1], ohlcv[:, 3]])
    frame = frame.loc[valid].copy()
    if frame.empty:
        raise ValueError("NSE bhavcopy contains no valid OHLCV rows")
    frame["PrevClose"] = frame["PrevClose"].where(np.isfinite(frame["PrevClose"]) & (frame["PrevClose"] > 0), 0.0)
    priority_map = {series: idx for idx, series in enumerate(EQ_SERIES)}
    frame["_prio"] = frame["Series"].map(priority_map)
    frame = frame.sort_values(["Symbol", "_prio"], kind="stable").drop_duplicates("Symbol", keep="first")
    return frame[["Symbol", "Series", "Open", "High", "Low", "Close", "Volume", "PrevClose"]].reset_index(drop=True)


def parse_udiff_bhavcopy_zip(day: date, payload: bytes) -> pd.DataFrame:
    """Parse modern NSE UDiFF bhavcopy ZIP retaining ``PrevClose`` for adjustment scaling."""
    raw = _read_single_csv_from_zip(payload)
    if not _UDIFF_REQUIRED.issubset(raw.columns):
        raise ValueError("Missing required UDiFF bhavcopy columns")
    dt_col = raw["TradDt"].str.strip()
    sgmt = raw["Sgmt"].str.strip().str.upper()
    src = raw["Src"].str.strip().str.upper()
    if not (dt_col.eq(day.isoformat()) & sgmt.eq("CM") & src.eq("NSE")).all():
        raise ValueError("UDiFF bhavcopy contains a different session or market segment")
    filtered = raw.loc[
        raw["FinInstrmTp"].str.strip().str.upper().eq("STK")
        & raw["SctySrs"].str.strip().str.upper().isin(EQ_SERIES)
    ]
    if filtered.empty:
        raise ValueError("UDiFF bhavcopy contains no cash-equity rows")
    renamed = pd.DataFrame({
        "Symbol": filtered["TckrSymb"].str.strip().str.upper(),
        "Series": filtered["SctySrs"].str.strip().str.upper(),
        "Open": filtered["OpnPric"],
        "High": filtered["HghPric"],
        "Low": filtered["LwPric"],
        "Close": filtered["ClsPric"],
        "Volume": filtered["TtlTradgVol"],
        "PrevClose": filtered["PrvsClsgPric"],
    })
    return _normalize_eod_rows(renamed)


def parse_legacy_bhavcopy_zip(day: date, payload: bytes) -> pd.DataFrame:
    """Parse pre-July-2024 NSE legacy equity bhavcopy ZIP (``cmDDMMMYYYYbhav.csv.zip``)."""
    raw = _read_single_csv_from_zip(payload)
    if not _LEGACY_REQUIRED.issubset(raw.columns):
        raise ValueError("Missing required legacy bhavcopy columns")
    if "TIMESTAMP" in raw.columns:
        expected = day.strftime("%d-%b-%Y").upper()
        if not raw["TIMESTAMP"].str.strip().str.upper().eq(expected).all():
            raise ValueError("Legacy bhavcopy TIMESTAMP does not match requested session")
    filtered = raw.loc[raw["SERIES"].str.strip().str.upper().isin(EQ_SERIES)]
    if filtered.empty:
        raise ValueError("Legacy bhavcopy contains no cash-equity rows")
    renamed = pd.DataFrame({
        "Symbol": filtered["SYMBOL"].str.strip().str.upper(),
        "Series": filtered["SERIES"].str.strip().str.upper(),
        "Open": filtered["OPEN"],
        "High": filtered["HIGH"],
        "Low": filtered["LOW"],
        "Close": filtered["CLOSE"],
        "Volume": filtered["TOTTRDQTY"],
        "PrevClose": filtered["PREVCLOSE"],
    })
    return _normalize_eod_rows(renamed)


def parse_any_bhavcopy_zip(day: date, payload: bytes) -> tuple[pd.DataFrame, str]:
    """Parse either UDiFF or legacy NSE equity bhavcopy ZIP and return ``(frame, format_name)``."""
    raw = _read_single_csv_from_zip(payload)
    if _UDIFF_REQUIRED.issubset(raw.columns):
        return parse_udiff_bhavcopy_zip(day, payload), "udiff"
    if _LEGACY_REQUIRED.issubset(raw.columns):
        return parse_legacy_bhavcopy_zip(day, payload), "legacy"
    raise ValueError("Unrecognized NSE bhavcopy CSV schema")


def repair_missing_daily_bars(
    frame: pd.DataFrame,
    symbol: str,
    eod_by_date: Mapping[date, pd.DataFrame],
    *,
    today: date | None = None,
    recent_days: int = 10,
    max_scale_gap_days: int = 7,
    scale_tolerance: float = 0.002,
) -> pd.DataFrame:
    """Fill missing weekday daily sessions from NSE bhavcopy rows with split-adjusted scaling.

    Only fills dates strictly after the frame's first bar. Dates older than ``recent_days``
    are repaired only strictly inside the existing span and only when a nearby prior bar
    exists to scale NSE raw prices onto adjusted history.
    """
    cleaned = drop_placeholder_bars(frame)
    if cleaned.empty or not isinstance(cleaned.index, pd.DatetimeIndex) or not eod_by_date:
        return cleaned
    if not all(col in cleaned.columns for col in _MIN_OHLC):
        return cleaned

    bare = symbol.strip().upper().removesuffix(".NS")
    ref_today = today or date.today()
    recent_cutoff = ref_today - timedelta(days=max(0, recent_days))

    working = cleaned.sort_index().copy()
    tz = working.index.tz
    existing_dates: list[date] = [ts.date() for ts in working.index]
    existing_set = set(existing_dates)
    first_day, last_day = existing_dates[0], existing_dates[-1]

    new_rows: dict[pd.Timestamp, dict[str, Any]] = {}
    filled_meta: dict[str, dict[str, Any]] = dict(working.attrs.get("filled_bars") or {})

    # Track known closes by date so adjacent repaired bars can chain accurately.
    closes_by_day: dict[date, float] = {
        ts.date(): float(val)
        for ts, val in zip(working.index, pd.to_numeric(working["Close"], errors="coerce"))
        if np.isfinite(val) and val > 0
    }

    for day in sorted(eod_by_date):
        if day.weekday() >= 5 or day in existing_set or day <= first_day:
            continue
        if day <= recent_cutoff and day >= last_day:
            continue
        table = eod_by_date[day]
        if table.empty or "Symbol" not in table.columns:
            continue
        match = table.loc[table["Symbol"].str.strip().str.upper() == bare]
        if match.empty:
            continue
        row = match.iloc[0]
        o, h, low, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        v = float(row["Volume"]) if "Volume" in row.index else 0.0
        prev_nse = float(row["PrevClose"]) if "PrevClose" in row.index else 0.0
        if not all(np.isfinite(val) for val in (o, h, low, c, v)) or min(o, h, low, c) <= 0:
            continue

        prior_days = [d for d in closes_by_day if d < day]
        prev_day = max(prior_days) if prior_days else None
        gap_days = (day - prev_day).days if prev_day is not None else 999
        factor = 1.0
        source = "nse_bhavcopy"
        if prev_nse > 0 and prev_day is not None and gap_days <= max_scale_gap_days:
            candidate = closes_by_day[prev_day] / prev_nse
            if np.isfinite(candidate) and candidate > 0 and abs(candidate - 1.0) > scale_tolerance:
                factor = candidate
                o, h, low, c = o * factor, h * factor, low * factor, c * factor
                v = v / factor
                source = f"nse_bhavcopy_scaled_x{factor:.4f}"
        elif day <= recent_cutoff:
            # Skip unscalable historical gaps rather than mixing unadjusted prices across splits.
            continue

        ts = pd.Timestamp(day, tz=tz) if tz is not None else pd.Timestamp(day)
        new_rows[ts] = {
            "Open": round(o, 4),
            "High": round(max(h, o, c), 4),
            "Low": round(min(low, o, c), 4),
            "Close": round(c, 4),
            "Volume": int(round(max(0.0, v))),
        }
        closes_by_day[day] = round(c, 4)
        existing_set.add(day)
        filled_meta[day.isoformat()] = {"source": source, "scale_factor": round(factor, 6)}

    if not new_rows:
        return cleaned

    added = pd.DataFrame.from_dict(new_rows, orient="index")
    for col in working.columns:
        if col not in added.columns:
            added[col] = np.nan
    added = added[list(working.columns)]
    combined = pd.concat([working, added]).sort_index()
    combined.attrs = dict(working.attrs)
    combined.attrs["filled_bars"] = filled_meta
    return combined


def nse_tick_size(price: float | Decimal) -> Decimal:
    """Return NSE cash-equity tick size by price band (effective 15 Apr 2025)."""
    try:
        dec = price if isinstance(price, Decimal) else Decimal(str(price))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid price for NSE tick lookup: {price!r}") from exc
    if not dec.is_finite() or dec <= 0:
        raise ValueError(f"Price must be finite and positive: {price!r}")
    if dec < Decimal("250"):
        return Decimal("0.01")
    if dec < Decimal("1000"):
        return Decimal("0.05")
    if dec < Decimal("5000"):
        return Decimal("0.10")
    if dec < Decimal("10000"):
        return Decimal("0.50")
    if dec < Decimal("20000"):
        return Decimal("1.00")
    return Decimal("5.00")


def round_to_nse_tick(
    price: float | Decimal,
    mode: Literal["down", "up", "nearest"] = "down",
) -> Decimal:
    """Round a positive price to its NSE cash-equity tick using Decimal arithmetic."""
    if mode not in _ROUND_MODES:
        raise ValueError(f"Unsupported rounding mode: {mode!r}")
    dec = price if isinstance(price, Decimal) else Decimal(str(price))
    tick = nse_tick_size(dec)
    steps = (dec / tick).to_integral_value(rounding=_ROUND_MODES[mode])
    return (steps * tick).quantize(tick)
