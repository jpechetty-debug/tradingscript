from dataclasses import replace
from datetime import date, datetime
from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import pytest

from core.config import IST
from core.market_capture import CaptureStore, Observation, parse_report, report_url
from scripts.capture_market_data import audit, export, run_due

DAY = date(2026, 11, 27)


def at(hour, minute=0, day=DAY):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=IST)


def constituents(n=501):
    rows = [f"SYM{i},EQ,IN{i:010d}" for i in range(n)]
    return ("Symbol,Series,ISIN Code\n" + "\n".join(rows)).encode()


def benchmark(day=DAY):
    return ("Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,Volume\n"
            f"Nifty 50,{day:%d-%m-%Y},24000,24100,23900,24020,20000\n").encode()


def bhavcopy(day=DAY):
    dest = BytesIO()
    with ZipFile(dest, "w") as archive:
        archive.writestr(
            "bhavcopy.csv",
            "TradDt,Sgmt,Src,TckrSymb,SctySrs,ISIN,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol\n"
            f"{day},CM,NSE,SYM0,EQ,IN0000000000,100,105,95,103,2000\n"
            f"{day},CM,NSE,SYM1,EQ,IN0000000001,100,90,95,103,2000\n"
            f"{day},CM,NSE,SYM2,BE,IN0000000002,100,105,95,103,2000\n",
        )
    return dest.getvalue()


def observation(kind, payload, receipt):
    return Observation(DAY, kind, report_url(DAY, kind), receipt, None, payload)


def test_capture_preserves_receipts_and_never_backdates_membership(tmp_path):
    store = CaptureStore(tmp_path / "capture.sqlite3")
    archived = observation("benchmark", benchmark(), at(12, day=date(2026, 11, 30)))
    store.save(archived)
    result, _ = audit(store, str(DAY), str(DAY), archived.received_at)
    assert result["saved_sessions"]["benchmark"] == 1
    assert result["timely_sessions"]["benchmark"] == 0
    assert result["sessions"][0]["membership_status"] == "MISSING_PRE_OPEN"
    assert result["sessions"][0]["members_with_bar"] is None
    with pytest.raises(ValueError, match="before the open"):
        store.save(observation("membership", constituents(), at(10)))

    timely = replace(archived, received_at=at(17))
    store.save(timely)
    store.save(replace(timely, received_at=at(18)))
    store.save(replace(timely, received_at=at(16)))
    assert store.get(DAY, "benchmark").received_at == at(16)
    assert store.get(DAY, "benchmark").timely


def test_capture_reports_symbol_gaps_and_exports_archived_values(tmp_path):
    store = CaptureStore(tmp_path / "capture.sqlite3")
    payload = constituents(500) + b"\nDUMMYHEG,EQ,DUM545A01024"
    store.save(observation("membership", payload, at(8)))
    store.save(observation("benchmark", benchmark(), at(17)))
    store.save(observation("stocks", bhavcopy(), at(17)))

    report, gaps = audit(store, str(DAY), str(DAY), at(18))
    assert report["timely_sessions"] == {"membership": 1, "benchmark": 1, "stocks": 1}
    assert report["sessions"][0]["status"] == "PARTIAL_STOCK_COVERAGE"
    assert report["sessions"][0]["members"] == 501
    assert report["sessions"][0]["stock_bars_expected"] == 500
    assert report["sessions"][0]["index_placeholders"] == ["DUMMYHEG"]
    assert report["sessions"][0]["members_with_bar"] == 1
    assert gaps[0] == {"session": str(DAY), "ticker": "SYM1", "isin": "IN0000000001", "series": "EQ",
                       "reason": "MISSING_OR_INVALID_BAR"}
    assert gaps[1]["ticker"] == "SYM10"
    assert "SYM2" in {gap["ticker"] for gap in gaps}
    assert "DUMMYHEG" not in {gap["ticker"] for gap in gaps}

    export(store, tmp_path, str(DAY), str(DAY))
    candles = pd.read_csv(tmp_path / "benchmark.csv")
    assert list(candles["Symbol"]) == ["^NSEI"]
    assert candles["received_at"].iat[0] == at(17).isoformat()
    assert candles["timely"].iat[0]


def test_unexpected_exchange_responses_are_rejected():
    with pytest.raises(ValueError, match="Incomplete or invalid"):
        parse_report(DAY, "membership", constituents(499))
    with pytest.raises(ValueError, match="different session"):
        parse_report(DAY, "benchmark", benchmark(date(2026, 11, 26)))
    with pytest.raises(ValueError, match="different session"):
        parse_report(DAY, "stocks", bhavcopy(date(2026, 11, 26)))


def test_scheduler_uses_exchange_cutoffs(tmp_path, monkeypatch):
    requests = []

    def fake_capture(store, day, kinds):
        requests.append((day, kinds))
        return []

    monkeypatch.setattr("scripts.capture_market_data.capture_missing", fake_capture)
    store = CaptureStore(tmp_path / "capture.sqlite3")
    run_due(store, at(8))
    run_due(store, at(10))
    run_due(store, at(15, 32))  # The closing auction is still running.
    run_due(store, at(17))
    run_due(store, at(23, 30))
    run_due(store, at(17, day=date(2026, 11, 28)))
    special = date(2026, 11, 8)
    run_due(store, at(13, day=special))
    run_due(store, at(15, day=special))
    run_due(store, at(17, day=special))
    run_due(store, at(20, day=special))
    assert requests == [(DAY, ("membership",)), (DAY, ("stocks",)), (DAY, ("benchmark", "stocks")),
                        (special, ("membership",)), (special, ("stocks",)), (special, ("benchmark", "stocks"))]
