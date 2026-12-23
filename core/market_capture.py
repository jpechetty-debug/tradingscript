"""Persist official NSE session files with their observed receipt times."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sqlite3
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import requests

from .config import IST
from .exchange_sessions import daily_session_close

NIFTY500 = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
NSE_ARCHIVES = "https://nsearchives.nseindia.com/content"
BENCHMARK = "^NSEI"
KINDS = ("membership", "benchmark", "stocks")
OHLCV = ("Open", "High", "Low", "Close", "Volume")
CASH_COLUMNS = dict(zip(("OpnPric", "HghPric", "LwPric", "ClsPric", "TtlTradgVol"), OHLCV))
INDEX_COLUMNS = dict(zip(("Open Index Value", "High Index Value", "Low Index Value", "Closing Index Value", "Volume"), OHLCV))
MEMBER_KEYS = ("Symbol", "Series", "ISIN Code")


def session_open(day: date) -> datetime:
    special_opens = {date(2026, 2, 1): time(9, 15), date(2026, 11, 8): time(14, 20)}
    return datetime.combine(day, special_opens.get(day, time(9, 15)), IST)


def report_url(day: date, kind: str) -> str:
    return {
        "membership": NIFTY500,
        "benchmark": f"{NSE_ARCHIVES}/indices/ind_close_all_{day:%d%m%Y}.csv",
        "stocks": f"{NSE_ARCHIVES}/cm/BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip",
    }[kind]


def _table(payload: bytes, required: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(BytesIO(payload), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    if frame.empty or not required.issubset(frame):
        raise ValueError("Exchange response has an empty or unexpected CSV schema")
    return frame


def _bars(frame: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    bars = frame.rename(columns=columns).copy()
    values = bars[list(OHLCV)].apply(pd.to_numeric, errors="coerce")
    for column in OHLCV:
        bars[column] = values[column]
    usable = np.isfinite(values.to_numpy(dtype=float)).all(axis=1)
    usable &= (values[list(OHLCV[:4])] > 0).all(axis=1)
    usable &= (values["Volume"] >= 0) & (values["High"] >= values[["Open", "Low", "Close"]].max(axis=1))
    usable &= values["Low"] <= values[["Open", "High", "Close"]].min(axis=1)
    return bars.loc[usable].copy()


def parse_report(day: date, kind: str, payload: bytes) -> pd.DataFrame:
    if kind == "membership":
        members = _table(payload, set(MEMBER_KEYS))[list(MEMBER_KEYS)].apply(lambda col: col.str.strip().str.upper())
        # NSE retains temporary demerger instruments in the index using DUM identifiers.
        placeholder = members["ISIN Code"].str.fullmatch(r"DUM[A-Z0-9]{9}")
        isin = members["ISIN Code"].str.fullmatch(r"IN[A-Z0-9]{10}")
        if (len(members) < 500 or not members["Symbol"].str.fullmatch(r"[A-Z0-9&._-]+").all()
                or not members["Series"].str.fullmatch(r"[A-Z0-9]{2}").all()
                or not (isin | placeholder).all()
                or members["Symbol"].duplicated().any() or members["ISIN Code"].duplicated().any()):
            raise ValueError("Incomplete or invalid Nifty 500 constituent list")
        return members.assign(IndexPlaceholder=placeholder).sort_values("Symbol", ignore_index=True)
    if kind == "benchmark":
        data = _table(payload, {"Index Name", "Index Date", *INDEX_COLUMNS})
        names = data["Index Name"].str.strip().str.casefold()
        index = data.loc[names.eq("nifty 50")]
        if len(index) != 1 or index["Index Date"].iat[0].strip() != day.strftime("%d-%m-%Y"):
            raise ValueError("Nifty 50 row is missing, ambiguous, or from a different session")
        bars = _bars(index, INDEX_COLUMNS)
        if bars.empty:
            raise ValueError("Nifty 50 has an invalid OHLCV row")
        return bars.assign(Symbol=BENCHMARK)[["Symbol", *OHLCV]]
    with ZipFile(BytesIO(payload)) as archive:
        files = [item for item in archive.infolist() if item.filename.lower().endswith(".csv")]
        if len(files) != 1 or files[0].file_size > 15_000_000:
            raise ValueError("Unexpected NSE equity bhavcopy archive")
        data = _table(archive.read(files[0]), {"TradDt", "Sgmt", "Src", "TckrSymb", "SctySrs", "ISIN", *CASH_COLUMNS})
    if not (data["TradDt"].eq(day.isoformat()) & data["Sgmt"].eq("CM") & data["Src"].eq("NSE")).all():
        raise ValueError("Equity bhavcopy contains a different session or market segment")
    stocks = data.rename(columns={"TckrSymb": "Symbol", "SctySrs": "Series", "ISIN": "ISIN Code"})
    for key in MEMBER_KEYS:
        stocks[key] = stocks[key].str.strip().str.upper()
    if stocks.duplicated(list(MEMBER_KEYS)).any():
        raise ValueError("Equity bhavcopy has duplicate instrument rows")
    bars = _bars(stocks, CASH_COLUMNS)
    if bars.empty:
        raise ValueError("Equity bhavcopy has no valid OHLCV rows")
    return bars[[*MEMBER_KEYS, *OHLCV]]


@dataclass(frozen=True)
class Observation:
    session: date
    kind: str
    source: str
    received_at: datetime
    last_modified: str | None
    payload: bytes

    @property
    def digest(self) -> str:
        return sha256(self.payload).hexdigest()

    @property
    def timely(self) -> bool:
        close = daily_session_close(self.session)
        if close is None or self.received_at.tzinfo is None:
            return False
        receipt = self.received_at.astimezone(IST)
        if self.kind == "membership":
            return receipt.date() == self.session and receipt < session_open(self.session)
        return close <= receipt <= datetime.combine(self.session, time(23, 59), IST)


def download_report(day: date, kind: str) -> Observation:
    response = requests.get(report_url(day, kind), timeout=(6, 15),
                            headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*", "Cache-Control": "no-cache"})
    response.raise_for_status()
    payload = response.content
    received_at = datetime.now(IST)
    if len(payload) > 8_000_000:
        raise ValueError("Exchange response exceeds the supported report size")
    return Observation(day, kind, response.url, received_at, response.headers.get("Last-Modified"), payload)


class CaptureStore:
    """Keep raw bytes and the earliest receipt for each distinct report vintage."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS observations (
                    session TEXT NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL,
                    received_at TEXT NOT NULL, last_modified TEXT, timely INTEGER NOT NULL,
                    digest TEXT NOT NULL, payload BLOB NOT NULL,
                    UNIQUE (session, kind, source, timely, digest)
                )
            """)

    def save(self, observation: Observation) -> None:
        if observation.received_at.tzinfo is None or observation.kind not in KINDS:
            raise ValueError("Capture requires a known report and an offset-aware receipt time")
        if observation.kind == "membership" and not observation.timely:
            raise ValueError("Current membership must be received before the open of its own session")
        parse_report(observation.session, observation.kind, observation.payload)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("""INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT (session, kind, source, timely, digest) DO UPDATE SET
                                received_at = excluded.received_at, last_modified = excluded.last_modified
                            WHERE excluded.received_at < observations.received_at""", (
                observation.session.isoformat(), observation.kind, observation.source,
                observation.received_at.astimezone(IST).isoformat(), observation.last_modified,
                int(observation.timely), observation.digest, observation.payload,
            ))

    def get(self, day: date, kind: str) -> Observation | None:
        with closing(sqlite3.connect(self.path)) as conn:
            row = conn.execute(
                """SELECT source, received_at, last_modified, payload FROM observations
                   WHERE session = ? AND kind = ? ORDER BY timely DESC, received_at, rowid LIMIT 1""",
                (day.isoformat(), kind),
            ).fetchone()
        return Observation(day, kind, row[0], datetime.fromisoformat(row[1]), row[2], row[3]) if row else None


def capture_missing(store: CaptureStore, day: date, kinds: tuple[str, ...]) -> list[str]:
    failures = []
    for kind in kinds:
        if store.get(day, kind) is not None:
            continue
        try:
            store.save(download_report(day, kind))
        except (OSError, requests.RequestException, ValueError, BadZipFile) as exc:
            failures.append(f"{day} {kind}: {exc}")
    return failures
