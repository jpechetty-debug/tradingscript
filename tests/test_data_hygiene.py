from __future__ import annotations

from datetime import date
from decimal import Decimal
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from core.data_hygiene import (
    drop_placeholder_bars,
    nse_tick_size,
    parse_any_bhavcopy_zip,
    parse_legacy_bhavcopy_zip,
    parse_udiff_bhavcopy_zip,
    repair_missing_daily_bars,
    round_to_nse_tick,
)


def _zip_csv(filename: str, csv_text: str) -> bytes:
    buf = BytesIO()
    with ZipFile(buf, "w") as zf:
        zf.writestr(filename, csv_text.encode("utf-8"))
    return buf.getvalue()


def test_drop_placeholder_bars_removes_flat_zero_volume_and_preserves_protected() -> None:
    idx = pd.to_datetime(["2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13"])
    df = pd.DataFrame({
        "Open": [100.0, 100.0, 102.0, 102.0],
        "High": [102.0, 100.0, 102.0, 102.0],
        "Low": [99.0, 100.0, 102.0, 102.0],
        "Close": [100.0, 100.0, 102.0, 102.0],
        "Volume": [5000.0, 0.0, 0.0, 10.0],
    }, index=idx)
    df.attrs["filled_bars"] = {"2026-11-12": {"source": "nse_bhavcopy"}}

    cleaned = drop_placeholder_bars(df)
    assert [d.date().isoformat() for d in cleaned.index] == ["2026-11-10", "2026-11-12", "2026-11-13"]
    assert cleaned.attrs["dropped_placeholder_bars"] == ["2026-11-11"]


def test_drop_placeholder_bars_returns_same_frame_when_clean_or_missing_cols() -> None:
    idx = pd.to_datetime(["2026-11-10"])
    clean = pd.DataFrame({"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.5], "Volume": [100.0]}, index=idx)
    assert drop_placeholder_bars(clean) is clean
    partial = pd.DataFrame({"Close": [10.0]}, index=idx)
    assert drop_placeholder_bars(partial) is partial


def test_parse_legacy_bhavcopy_zip_prefers_eq_series_and_validates_timestamp() -> None:
    day = date(2024, 6, 28)
    csv_text = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,TOTTRDQTY,PREVCLOSE,TIMESTAMP\n"
        "RELIANCE,BE,2900,2950,2890,2940,1000,2910,28-JUN-2024\n"
        "RELIANCE,EQ,2901,2955,2895,2945,500000,2911,28-JUN-2024\n"
        "BAD,EQ,100,90,95,98,1000,97,28-JUN-2024\n"
    )
    payload = _zip_csv("cm28JUN2024bhav.csv", csv_text)
    parsed = parse_legacy_bhavcopy_zip(day, payload)
    assert len(parsed) == 1
    assert parsed.iloc[0]["Symbol"] == "RELIANCE"
    assert parsed.iloc[0]["Series"] == "EQ"
    assert parsed.iloc[0]["Close"] == 2945.0
    assert parsed.iloc[0]["PrevClose"] == 2911.0

    with pytest.raises(ValueError, match="TIMESTAMP"):
        parse_legacy_bhavcopy_zip(date(2024, 6, 27), payload)

    any_parsed, fmt = parse_any_bhavcopy_zip(day, payload)
    assert fmt == "legacy"
    assert len(any_parsed) == 1


def test_parse_udiff_bhavcopy_zip_retains_prev_close() -> None:
    day = date(2026, 11, 20)
    csv_text = (
        "TradDt,Sgmt,Src,FinInstrmTp,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol,PrvsClsgPric\n"
        "2026-11-20,CM,NSE,STK,TCS,EQ,4100,4150,4080,4125,900000,4090\n"
        "2026-11-20,CM,NSE,ETF,NIFTYBEES,EQ,260,262,259,261,1000,260\n"
    )
    payload = _zip_csv("BhavCopy_NSE_CM_0_0_0_20261120_F_0000.csv", csv_text)
    parsed = parse_udiff_bhavcopy_zip(day, payload)
    assert list(parsed["Symbol"]) == ["TCS"]
    assert parsed.iloc[0]["PrevClose"] == 4090.0

    any_parsed, fmt = parse_any_bhavcopy_zip(day, payload)
    assert fmt == "udiff"
    assert len(any_parsed) == 1


def test_repair_missing_daily_bars_scales_split_adjusted_and_skips_unscalable_old_gap() -> None:
    idx = pd.to_datetime(["2026-01-05", "2026-01-07", "2026-10-01", "2026-11-20"])
    # Prior close on 2026-01-05 is 500 (split-adjusted 2:1), while NSE raw PREVCLOSE is 1000.
    frame = pd.DataFrame({
        "Open": [495.0, 512.0, 600.0, 620.0],
        "High": [505.0, 518.0, 610.0, 625.0],
        "Low": [490.0, 508.0, 595.0, 615.0],
        "Close": [500.0, 515.0, 605.0, 622.0],
        "Volume": [2000.0, 2200.0, 1500.0, 1800.0],
    }, index=idx)

    eod = {
        date(2026, 1, 6): pd.DataFrame([{
            "Symbol": "INFY", "Series": "EQ",
            "Open": 1004.0, "High": 1030.0, "Low": 996.0, "Close": 1020.0, "Volume": 1000.0, "PrevClose": 1000.0,
        }]),
        date(2026, 5, 1): pd.DataFrame([{
            "Symbol": "INFY", "Series": "EQ",
            "Open": 1100.0, "High": 1120.0, "Low": 1090.0, "Close": 1110.0, "Volume": 500.0, "PrevClose": 1095.0,
        }]),
    }

    repaired = repair_missing_daily_bars(frame, "INFY.NS", eod, today=date(2026, 11, 21), recent_days=10)
    assert pd.Timestamp("2026-01-06") in repaired.index
    assert pd.Timestamp("2026-05-01") not in repaired.index  # >7d from prior bar; skipped safely
    row = repaired.loc[pd.Timestamp("2026-01-06")]
    assert row["Open"] == pytest.approx(502.0)
    assert row["Close"] == pytest.approx(510.0)
    assert row["Volume"] == 2000
    assert repaired.attrs["filled_bars"]["2026-01-06"]["scale_factor"] == pytest.approx(0.5)


def test_nse_tick_size_and_rounding_all_bands() -> None:
    expected_bands = [
        (100, Decimal("0.01")),
        (249.99, Decimal("0.01")),
        (250, Decimal("0.05")),
        (999.95, Decimal("0.05")),
        (1000, Decimal("0.10")),
        (4999.9, Decimal("0.10")),
        (5000, Decimal("0.50")),
        (9999.5, Decimal("0.50")),
        (10000, Decimal("1.00")),
        (19999, Decimal("1.00")),
        (20000, Decimal("5.00")),
    ]
    for price, tick in expected_bands:
        assert nse_tick_size(price) == tick

    assert round_to_nse_tick(500.07, "down") == Decimal("500.05")
    assert round_to_nse_tick(500.07, "up") == Decimal("500.10")
    assert round_to_nse_tick(500.08, "nearest") == Decimal("500.10")
    assert round_to_nse_tick(21003.4, "down") == Decimal("21000.00")

    with pytest.raises(ValueError):
        nse_tick_size(0)
    with pytest.raises(ValueError):
        nse_tick_size(np.nan)
    with pytest.raises(ValueError):
        round_to_nse_tick(100.0, "sideways")  # type: ignore[arg-type]


def test_fetch_daily_batch_strips_yahoo_placeholder_bars() -> None:
    from unittest.mock import patch
    from core.config import SystemConfig
    from core.data_provider import fetch_daily_batch

    cfg = SystemConfig()
    object.__setattr__(cfg, "USE_FYERS", False)
    object.__setattr__(cfg, "DAILY_PERIOD", "1y")
    object.__setattr__(cfg, "BENCHMARK", "RELIANCE.NS")
    object.__setattr__(cfg, "YFINANCE_CACHE_TTL_HOURS", 0)
    object.__setattr__(cfg, "YFINANCE_NEGATIVE_CACHE_TTL_HOURS", 0)
    object.__setattr__(cfg, "YFINANCE_MIN_CHUNK_INTERVAL", 0)

    idx = pd.to_datetime(["2026-11-16", "2026-11-17", "2026-11-18"])
    fake = pd.DataFrame({
        "open": [100.0, 102.0, 102.0],
        "high": [103.0, 102.0, 105.0],
        "low": [99.0, 102.0, 101.0],
        "close": [102.0, 102.0, 104.0],
        "volume": [1000.0, 0.0, 2000.0],
    }, index=idx)

    with patch("core.data_provider._yf_download_chunk", return_value=fake):
        out = fetch_daily_batch(["RELIANCE.NS"], cfg)

    assert [d.date().isoformat() for d in out["RELIANCE.NS"].index] == ["2026-11-16", "2026-11-18"]
    assert out["RELIANCE.NS"].attrs["dropped_placeholder_bars"] == ["2026-11-17"]
