"""Advisory-only NSE corporate filings, Google News India headlines, and ASM/GSM surveillance checks.

Adapted under the MIT License from niftytrader36/india-swing-trader v0.1.1
(commit 8c9424809c52d60ae8cef52c4a5f1ed2bf499e64). See third_party/india_swing_trader/LICENSE.

Safety invariants:
- Strictly advisory: verdicts are ``"PASS"`` or ``"REVIEW"`` (never a buy signal or score boost).
- Replay safe: ``asof`` excludes items published after ``asof + 10 min``.
- Fail closed: unreachable feeds produce ``REVIEW``; missing/stale surveillance is ``UNVERIFIED``.
- Never mutates factor scores, positions, paper ledger, or submits broker orders.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import email.utils
import gzip
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Literal, Mapping, Protocol, Sequence
import urllib.parse
import xml.etree.ElementTree as ET

import requests

from .config import IST
from .runtime_paths import RUNTIME_PATHS, RuntimePaths
from .snapshots import write_json_atomic
from .universe import TICKER_TO_SECTOR

log = logging.getLogger("sovereign.news_review")

NSE_HOME = "https://www.nseindia.com/"
NSE_WARM_URLS: tuple[str, ...] = (
    "https://www.nseindia.com/companies-listing/corporate-filings-insider-trading",
    NSE_HOME,
)
NSE_ANN_URL = (
    "https://www.nseindia.com/api/corporate-announcements"
    "?index=equities&symbol={symbol}&from_date={start}&to_date={end}"
)
NSE_RSS_URL = "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml"
NSE_ASM_URL = "https://www.nseindia.com/api/reportASM"
NSE_GSM_URL = "https://www.nseindia.com/api/reportGSM"
NSE_BOARD_MEETINGS_URL = (
    "https://www.nseindia.com/api/corporate-board-meetings"
    "?index=equities&from_date={start}&to_date={end}"
)
GNEWS_RSS_URL = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"

NSE_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
)
TOOL_UA = "Mozilla/5.0 (compatible; SovereignEngineNewsReview/1.0)"
MAX_RESPONSE_BYTES = 2_000_000
FILING_DAYS = 30
HEADLINE_DAYS = 14
MAX_HEADLINES = 10
MAX_FILINGS = 15
DEFAULT_SURVEILLANCE_MAX_AGE_HOURS = 36.0
DEFAULT_REQUEST_SPACING_S = 1.0

ANN_TAGS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pattern, re.I))
    for name, pattern in [
        ("results", r"financial result|integrated filing.{0,3}financ|results? update|limited review"),
        ("board meeting", r"board meeting|outcome of (?:the )?board"),
        ("dividend/bonus/split", r"\bdividend\b|\bbonus\b|sub-?division|stock split|split of|record date|book closure"),
        ("buyback", r"\bbuy-?back\b"),
        ("deal", r"acquisition|amalgamation|merger|demerger|scheme of arrangement|sale or disposal|"
                 r"divest|disinvest|joint venture|restructuring|\bstake\b|binding agreement"),
        ("order win", r"\border(?:s)? (?:win|received|inflow|bagged|worth)|bagging|award(?:ed|ing)? of|"
                      r"letter of award|\bLoA\b|receipt of (?:an? )?order|work order|purchase order"),
        ("rating", r"credit rating|\bCRISIL\b|\bICRA\b|\bCARE Ratings\b|India Ratings"),
        ("management", r"change in director|appointment|resignation|cessation|\bKMP\b|key managerial|"
                       r"change in management|managing director|\bCEO\b|\bCFO\b|company secretary|auditor"),
        ("regulatory", r"action\(s\) taken or orders passed|\bSEBI\b.{0,40}(?:order|notice|penalt)|"
                       r"show cause|penalt|\border(?:s)? passed\b|\bNCLT\b|\bCCI\b|regulator|GST demand|tax demand"),
        ("capital", r"allotment|preferential|\bQIP\b|rights issue|debenture|\bNCD\b|fund rais|"
                    r"initial public offer|\bIPO\b|\bESOP|\bESOS|warrants"),
        ("insider/SAST", r"insider trading|takeover|\bSAST\b|regulation 31|\bpledge|encumbrance"),
        ("clarification", r"news verification|clarification"),
        ("meeting/call", r"analysts?/institutional|con\.? call|earnings call|investor meet|investor presentation"),
        ("risk", r"\bdefault\b|insolvency|\bIBC\b|\bfraud\b|forensic|\braid\b|search and seizure|"
                 r"winding up|delay in (?:payment|servicing)|suspension of (?:trading|operations|production|plant|"
                 r"manufacturing)|shut ?down|strike|lock ?out|recall|fire at|accident"),
    ]
]

ROUTINE_ANN = re.compile(
    r"closure of trading window|trading window|loss of share certificate|duplicate share|"
    r"newspaper publication|newspaper advertisement|copy of newspaper|shareholding pattern|"
    r"reconciliation of share capital|investor grievance|statement of investor|postal ballot|"
    r"e-?voting|scrutinizer|agm|egm|annual report|certificate under sebi|declaration of nav|"
    r"compliance certificate|reg\.? ?74",
    re.I,
)

HEADLINE_TAGS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pattern, re.I))
    for name, pattern in [
        ("results", r"\bQ[1-4]\b|\bresults?\b|\bearnings\b|\bnet profit\b|"
                    r"\bprofit (?:rises|falls|jumps|drops|up|down)|\brevenue\b|\bPAT\b|\bEBITDA\b|\bguidance\b"),
        ("order win", r"\border(?:s)? (?:win|worth|from|inflow)|\bbags?\b.{0,30}\border|"
                      r"\bwins?\b.{0,30}\b(?:order|contract)\b|\bcontract worth\b"),
        ("analyst", r"\bupgrade[sd]?\b|\bdowngrade[sd]?\b|target price|price target|\bbuy rating\b|\bsell rating\b|"
                    r"\boverweight\b|\bunderweight\b|\boutperform\b|\bbrokerage[s]?\b|\bJefferies\b|\bCLSA\b|"
                    r"\bMorgan Stanley\b|\bGoldman\b|\bBernstein\b|\bMacquarie\b|\bNomura\b"),
        ("deal", r"\bacqui(?:re|res|red|sition)\b|\bmerger\b|\bdemerger\b|\btakeover\b|\bdeal\b|\bstake\b|\bbuyout\b"),
        ("dividend/bonus/split", r"\bdividend\b|\bbonus\b|\bstock split\b|\bsplit\b|\brecord date\b|\bbuy-?back\b"),
        ("rating", r"\bcredit rating\b|\bCRISIL\b|\bICRA\b|\bMoody['’]?s\b|\bFitch\b|\bS&P\b"),
        ("management", r"\bCEO\b|\bCFO\b|\bMD\b|\bchairman\b|\bresign|\bsteps down\b|\bappoint|\bsuccession\b"),
        ("regulatory", r"\bSEBI\b|\bNCLT\b|\bCCI\b|\bpenalty\b|\bshow[- ]cause\b|\bprobe\b|\binvestigation\b|"
                       r"\bcourt\b|\btribunal\b|\bED\b|\bincome tax\b|\bGST\b|\bban\b"),
        ("block/bulk deal", r"\bblock deal\b|\bbulk deal\b|\bOFS\b|\boffer for sale\b|\bstake sale\b|"
                            r"\bpromoters? (?:sell|buy)"),
        ("capital", r"\bIPO\b|\bQIP\b|\brights issue\b|\bfund ?rais|\bNCD\b|\bpreferential\b"),
        ("risk", r"\bdefault\b|\binsolvency\b|\bfraud\b|\braid\b|\bpledge\b|\bleak(?:ed|s)?\b|\bdowngrade\b"),
        ("policy", r"\bPLI\b|\bbudget\b|\bpolicy\b|\bgovernment\b|\bministry\b|\btariffs?\b|\bduty\b|\bsubsid"),
        ("macro", r"\bRBI\b|\brepo rate\b|\bMPC\b|\binflation\b|\bCPI\b|\bGDP\b|\bFIIs?\b|\bFPIs?\b|\bDIIs?\b|"
                  r"\brupee\b|\bcrude\b"),
    ]
]

JUNK_HEADLINE = re.compile(
    r"prediction for \w+day|levels? for (?:mon|tues|wednes|thurs|fri)day|(?:share|stock) price(?: today| live)?$|"
    r"(?:stock|investor|trader) analysis\b|stocks? to (?:watch|buy) in \d{4}|compared \d{4}$|"
    r"\bvs\b.*\d{4}$|^what (?:is|are) |share price today|on NSE/BSE$|stock holdings$|52 week high streak|"
    r"\bCAGR vs\b",
    re.I,
)

RED_FILING_TAGS = frozenset({"regulatory", "risk"})
CHECK_FILING_TAGS = frozenset({"rating", "capital", "deal", "clarification"})
RED_HEADLINE_TAGS = frozenset({"risk", "regulatory", "block/bulk deal"})

# Keyed to Sovereign Engine's actual sector identifiers (core/universe.py::SECTORS).
SECTOR_QUERY: dict[str, str] = {
    "AUTO": '"auto stocks" OR "Nifty Auto" OR "auto sales" OR "auto ancillary"',
    "CHEMICALS": '"chemical stocks" OR "specialty chemicals" OR "agrochemical stocks"',
    "DEFENCE": '"defence stocks" OR "order inflow" OR "HAL" OR "BEL"',
    "ENERGY": '"oil and gas stocks" OR "power stocks" OR "Nifty Energy" OR "crude oil"',
    "FINANCIALS": '"bank stocks" OR "NBFC stocks" OR "Nifty Bank" OR "Nifty Financial"',
    "FMCG": '"FMCG stocks" OR "Nifty FMCG" OR "consumption stocks"',
    "INDUSTRIALS": '"capital goods stocks" OR "infra stocks" OR "capex" OR "engineering stocks"',
    "IT": '"IT stocks" OR "Nifty IT" OR "IT services" OR "Indian IT"',
    "METALS": '"metal stocks" OR "Nifty Metal" OR "steel prices" OR "aluminium prices"',
    "PHARMA": '"pharma stocks" OR "Nifty Pharma" OR "healthcare stocks" OR "USFDA"',
    "REALTY": '"realty stocks" OR "Nifty Realty" OR "housing sales"',
    "TELECOM": '"telecom stocks" OR "telecom tariff" OR "Bharti Airtel"',
}

_SAFE_TICKER_RE = re.compile(r"^[A-Z0-9&._-]{1,24}(?:\.NS)?$")
_XML_UNSAFE_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.I)


class NewsReviewError(RuntimeError):
    """Raised when an upstream news, filing, or surveillance fetch fails safely."""


class NewsFetcher(Protocol):
    def get(self, url: str, kind: str = "rss") -> bytes: ...


@dataclass(frozen=True)
class NewsFlag:
    level: Literal["red", "check", "info"]
    text: str


@dataclass
class TickerNewsSnapshot:
    ticker: str
    nse_symbol: str
    company_name: str
    filings: list[dict[str, Any]] = field(default_factory=list)
    headlines: list[dict[str, Any]] = field(default_factory=list)
    filings_ok: bool = False
    headlines_ok: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class TickerNewsReview:
    ticker: str
    sector: str | None
    verdict: Literal["PASS", "REVIEW"]
    summary: str
    flags: list[dict[str, str]]
    filings: list[dict[str, Any]]
    headlines: list[dict[str, Any]]
    filings_ok: bool
    headlines_ok: bool
    surveillance: dict[str, Any]
    notes: list[str]
    fetched_at: str
    asof: str


def normalize_ticker(ticker: str) -> str:
    cleaned = ticker.strip().upper()
    if not cleaned or not _SAFE_TICKER_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid NSE ticker identifier: {ticker!r}")
    return cleaned if cleaned.endswith(".NS") else f"{cleaned}.NS"


def nse_symbol(ticker: str) -> str:
    return normalize_ticker(ticker).removesuffix(".NS")


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(text)
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (TypeError, ValueError, IndexError):
        pass
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt).replace(tzinfo=IST).astimezone(timezone.utc)
        except ValueError:
            continue
    try:
        iso = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return iso.replace(tzinfo=IST).astimezone(timezone.utc) if iso.tzinfo is None else iso.astimezone(timezone.utc)
    except ValueError:
        return None


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _tag_text(text: str, rules: Sequence[tuple[str, re.Pattern[str]]]) -> list[str]:
    return [name for name, pattern in rules if pattern.search(text)]


def _safe_parse_xml(payload: bytes) -> ET.Element:
    if len(payload) > MAX_RESPONSE_BYTES:
        raise NewsReviewError("XML payload exceeds safety limit")
    if _XML_UNSAFE_RE.search(payload):
        raise NewsReviewError("Rejected XML containing DTD/ENTITY declaration")
    try:
        return ET.fromstring(payload)
    except ET.ParseError as exc:
        raise NewsReviewError(f"Malformed XML feed: {exc}") from exc


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element, name: str) -> str:
    for child in element:
        if _local_tag(child.tag) == name:
            return (child.text or "").strip()
    return ""


def _short_company_name(name: str) -> str:
    cleaned = re.sub(
        r"\b(limited|ltd\.?|india|industries|corporation|corp\.?|company|co\.?|private|pvt\.?)\b",
        "",
        name,
        flags=re.I,
    )
    return _clean_text(cleaned)


class HttpNewsFetcher:
    """Rate-limited HTTP client supporting NSE cookie warmup and bounded response sizes."""

    def __init__(self, *, spacing_s: float = DEFAULT_REQUEST_SPACING_S, timeout: tuple[float, float] = (5.0, 15.0)) -> None:
        self._spacing_s = max(0.0, spacing_s)
        self._timeout = timeout
        self._last_request = 0.0
        self._session = requests.Session()
        self._nse_warmed = False

    def _pace(self) -> None:
        wait = self._spacing_s - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)

    def _warm_nse(self) -> None:
        if self._nse_warmed:
            return
        headers = {"User-Agent": NSE_UA, "Accept": "text/html,application/xhtml+xml,*/*"}
        for url in NSE_WARM_URLS:
            try:
                self._pace()
                self._session.get(url, headers=headers, timeout=self._timeout)
            except requests.RequestException:
                continue
            finally:
                self._last_request = time.monotonic()
        self._nse_warmed = True

    def get(self, url: str, kind: str = "rss") -> bytes:
        if kind == "nse":
            self._warm_nse()
            headers = {
                "User-Agent": NSE_UA,
                "Accept": "application/json,text/plain,*/*",
                "Referer": NSE_HOME,
            }
        elif kind == "archive":
            headers = {"User-Agent": NSE_UA, "Accept": "*/*"}
        else:
            headers = {"User-Agent": TOOL_UA, "Accept": "application/rss+xml,application/xml,text/xml,*/*"}
        self._pace()
        try:
            with self._session.get(url, headers=headers, timeout=self._timeout, stream=True) as resp:
                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_content(chunk_size=65_536):
                    total += len(chunk)
                    if total > MAX_RESPONSE_BYTES:
                        raise NewsReviewError(f"Response from {url} exceeded {MAX_RESPONSE_BYTES} bytes")
                    chunks.append(chunk)
                raw = b"".join(chunks)
                encoding = (resp.headers.get("Content-Encoding") or "").lower()
                if "gzip" in encoding and raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        raise NewsReviewError("Decompressed response exceeded safety limit")
                return raw
        except requests.RequestException as exc:
            raise NewsReviewError(str(exc)) from exc
        finally:
            self._last_request = time.monotonic()


def parse_nse_announcements(payload: bytes, symbol: str) -> list[dict[str, Any]]:
    try:
        rows = json.loads(payload.decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise NewsReviewError(f"Invalid NSE announcements JSON: {exc}") from exc
    if not isinstance(rows, list):
        raise NewsReviewError("Unexpected NSE announcements schema")
    bare = symbol.strip().upper().removesuffix(".NS")
    items: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_sym = _clean_text(row.get("symbol")).upper()
        if row_sym and row_sym != bare:
            continue
        subject = _clean_text(row.get("desc") or row.get("subject"))
        body = _clean_text(row.get("attchmntText") or row.get("text"))
        combined = f"{subject} {body}".strip()
        ts = _parse_time(row.get("an_dt") or row.get("sort_date"))
        link = _clean_text(row.get("attchmntFile") or row.get("link"))
        items.append({
            "symbol": bare,
            "seq": _clean_text(row.get("seq_id") or f"{subject}:{ts.isoformat() if ts else ''}"),
            "subject": subject,
            "text": body[:300],
            "link": link,
            "published_at": ts.isoformat() if ts else None,
            "tags": _tag_text(combined, ANN_TAGS),
            "routine": bool(ROUTINE_ANN.search(subject)),
            "source": "nse_announcements",
        })
    return items


def parse_nse_rss(payload: bytes, symbol_names: Mapping[str, str]) -> list[dict[str, Any]]:
    root = _safe_parse_xml(payload)
    wanted = {k.strip().upper().removesuffix(".NS"): v.strip().lower() for k, v in symbol_names.items() if v.strip()}
    items: list[dict[str, Any]] = []
    for elem in root.iter():
        if _local_tag(elem.tag) != "item":
            continue
        title = _clean_text(_child_text(elem, "title"))
        desc = _clean_text(_child_text(elem, "description"))
        hay = f"{title} {desc}".lower()
        ts = _parse_time(_child_text(elem, "pubDate"))
        link = _clean_text(_child_text(elem, "link"))
        for sym, cname in wanted.items():
            short = _short_company_name(cname).lower()
            if (short and len(short) >= 4 and short in hay) or re.search(rf"\b{re.escape(sym.lower())}\b", hay):
                items.append({
                    "symbol": sym,
                    "seq": _clean_text(link or f"{title}:{ts.isoformat() if ts else ''}"),
                    "subject": title,
                    "text": desc[:300],
                    "link": link,
                    "published_at": ts.isoformat() if ts else None,
                    "tags": _tag_text(f"{title} {desc}", ANN_TAGS),
                    "routine": bool(ROUTINE_ANN.search(title)),
                    "source": "nse_rss",
                })
    return items


def parse_gnews_rss(payload: bytes, label: str) -> list[dict[str, Any]]:
    root = _safe_parse_xml(payload)
    items: list[dict[str, Any]] = []
    for elem in root.iter():
        if _local_tag(elem.tag) != "item":
            continue
        title = _clean_text(_child_text(elem, "title"))
        if not title:
            continue
        publisher = ""
        for child in elem:
            if _local_tag(child.tag) == "source":
                publisher = _clean_text(child.text)
                break
        ts = _parse_time(_child_text(elem, "pubDate"))
        link = _clean_text(_child_text(elem, "link"))
        items.append({
            "label": label,
            "title": title,
            "publisher": publisher,
            "link": link,
            "published_at": ts.isoformat() if ts else None,
            "tags": _tag_text(title, HEADLINE_TAGS),
            "source": "google_news_rss",
        })
    return items


def _dedupe(items: list[dict[str, Any]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    seen: set[tuple[str, ...]] = set()
    unique: list[dict[str, Any]] = []
    for item in items:
        key = tuple(str(item.get(field) or "").lower() for field in key_fields)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _in_window(items: list[dict[str, Any]], end_utc: datetime, days: int) -> list[dict[str, Any]]:
    start_utc = end_utc - timedelta(days=days)
    ahead_utc = end_utc + timedelta(minutes=10)
    kept: list[dict[str, Any]] = []
    for item in items:
        ts = _parse_time(item.get("published_at"))
        if ts is None or start_utc <= ts <= ahead_utc:
            kept.append(item)
    return kept


def _gnews_query(query: str, end_utc: datetime, *, live: bool, days: int) -> str:
    if live:
        return f"{query} when:{days}d"
    end_ist = end_utc.astimezone(IST).date()
    return f"{query} after:{(end_ist - timedelta(days=days)).isoformat()} before:{(end_ist + timedelta(days=1)).isoformat()}"


def fetch_headlines(
    fetcher: NewsFetcher,
    query: str,
    end_utc: datetime,
    *,
    live: bool,
    days: int = HEADLINE_DAYS,
    label: str = "",
) -> list[dict[str, Any]]:
    encoded = urllib.parse.quote_plus(_gnews_query(query, end_utc, live=live, days=days))
    raw = fetcher.get(GNEWS_RSS_URL.format(query=encoded), "rss")
    items = _in_window(_dedupe(parse_gnews_rss(raw, label or query), ("title",)), end_utc, days)
    items = [item for item in items if not JUNK_HEADLINE.search(str(item["title"]))]
    items.sort(key=lambda item: _parse_time(item.get("published_at")) or end_utc, reverse=True)
    return items[:MAX_HEADLINES]


def fetch_ticker_news(
    fetcher: NewsFetcher,
    ticker: str,
    *,
    company_name: str = "",
    end_utc: datetime,
    live: bool,
    filing_days: int = FILING_DAYS,
    headline_days: int = HEADLINE_DAYS,
) -> TickerNewsSnapshot:
    canon = normalize_ticker(ticker)
    bare = nse_symbol(canon)
    snap = TickerNewsSnapshot(ticker=canon, nse_symbol=bare, company_name=company_name)
    start_ist = (end_utc - timedelta(days=filing_days)).astimezone(IST)
    end_ist = end_utc.astimezone(IST)

    filings: list[dict[str, Any]] = []
    try:
        ann_url = NSE_ANN_URL.format(
            symbol=urllib.parse.quote(bare, safe="-&"),
            start=start_ist.strftime("%d-%m-%Y"),
            end=end_ist.strftime("%d-%m-%Y"),
        )
        filings = parse_nse_announcements(fetcher.get(ann_url, "nse"), bare)
        snap.filings_ok = True
    except NewsReviewError as exc:
        snap.notes.append(f"NSE announcements unavailable: {exc}")
        if live:
            try:
                filings = parse_nse_rss(fetcher.get(NSE_RSS_URL, "archive"), {bare: company_name or bare})
                snap.notes.append("Used NSE public RSS fallback (current-day items only).")
            except NewsReviewError as exc2:
                snap.notes.append(f"NSE RSS fallback unavailable: {exc2}")

    filings = [
        item for item in _in_window(_dedupe(filings, ("seq", "subject")), end_utc, filing_days)
        if not item.get("routine")
    ]
    filings.sort(key=lambda item: _parse_time(item.get("published_at")) or end_utc, reverse=True)
    snap.filings = filings[:MAX_FILINGS]

    short = _short_company_name(company_name) if company_name else ""
    query = f'"{short}"' if short else f'"{bare}" NSE share'
    try:
        snap.headlines = fetch_headlines(fetcher, query, end_utc, live=live, days=headline_days, label=canon)
        snap.headlines_ok = True
    except NewsReviewError as exc:
        snap.notes.append(f"Headlines unavailable: {exc}")

    return snap


def evaluate_flags(snapshot: TickerNewsSnapshot, end_utc: datetime) -> list[NewsFlag]:
    """Identify filing/headline items requiring human review before any trade decision."""
    out: list[NewsFlag] = []
    results_seen = False

    for filing in snapshot.filings:
        ts = _parse_time(filing.get("published_at"))
        day_label = ts.astimezone(IST).strftime("%d %b") if ts else "recent"
        tags = set(filing.get("tags") or ())
        subject = str(filing.get("subject") or "")
        text = str(filing.get("text") or "")
        combined = f"{subject} {text}"

        if "capital" in tags and re.search(r"ESOP|ESOS|ESPS|employee stock", combined, re.I) and not re.search(
            r"preferential|QIP|rights issue|warrant", combined, re.I
        ):
            tags.discard("capital")

        what = subject
        if text and re.match(r"(?i)press release|general updates?|updates?|announcement", subject):
            match = re.search(r'titled\s+["\u201c]([^"\u201d]+)', text)
            what = match.group(1) if match else text[:140]

        red_hits = tags & RED_FILING_TAGS
        pledge_hit = "insider/SAST" in tags and bool(re.search(r"pledge|encumbrance", combined, re.I))
        if red_hits or pledge_hit:
            label = "/".join(sorted(red_hits | ({"insider/SAST"} if pledge_hit else set())))
            out.append(NewsFlag("red", f"{label} filing on {day_label}: {what}"))
        elif "management" in tags and re.search(r"resignation|cessation", combined, re.I):
            out.append(NewsFlag("check", f"Management exit filed on {day_label}: {what[:120]}"))
        elif tags & CHECK_FILING_TAGS:
            label = "/".join(sorted(tags & CHECK_FILING_TAGS))
            out.append(NewsFlag("check", f"{label} filing on {day_label}: {what}"))
        elif "results" in tags and not results_seen and ts is not None and (end_utc - ts).days <= 10:
            results_seen = True
            out.append(NewsFlag("info", f"Results filed on {day_label}: review numbers and guidance."))
        elif "order win" in tags:
            out.append(NewsFlag("info", f"Order filing on {day_label}: {what}"))

    for headline in snapshot.headlines:
        bad = set(headline.get("tags") or ()) & RED_HEADLINE_TAGS
        if bad:
            pub = str(headline.get("publisher") or "news")
            out.append(NewsFlag("check", f"Headline ({'/'.join(sorted(bad))}, {pub}): {headline['title']}"))

    seen: set[str] = set()
    unique: list[NewsFlag] = []
    for flag in out:
        if flag.text not in seen:
            seen.add(flag.text)
            unique.append(flag)
    rank = {"red": 0, "check": 1, "info": 2}
    unique.sort(key=lambda flag: rank[flag.level])
    return unique


def verdict_for(snapshot: TickerNewsSnapshot, flags: Sequence[NewsFlag]) -> tuple[Literal["PASS", "REVIEW"], str]:
    red = [flag.text for flag in flags if flag.level == "red"]
    chk = [flag.text for flag in flags if flag.level == "check"]
    if red:
        extra = f"; {len(red) + len(chk) - 1} more item(s)" if len(red) + len(chk) > 1 else ""
        return "REVIEW", f"Red flag: {red[0]}{extra}"
    if chk:
        extra = f"; {len(chk) - 1} more" if len(chk) > 1 else ""
        return "REVIEW", f"Read first: {chk[0]}{extra}"
    if not snapshot.filings_ok and not snapshot.headlines_ok:
        return "REVIEW", "News not checked (feeds did not answer); inspect NSE announcements manually."
    detail = f"{len(snapshot.filings)} NSE filing(s) / {len(snapshot.headlines)} headline(s)"
    if not snapshot.filings_ok:
        detail += " (NSE announcements unavailable)"
    return "PASS", f"No red flags in {detail}. Advisory only — not a buy signal."


def _extract_symbols(payload: Any) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    if isinstance(payload, dict):
        for key in ("longterm", "shortterm", "data", "rows"):
            val = payload.get(key)
            if isinstance(val, dict) and isinstance(val.get("data"), list):
                found.extend(_extract_symbols(val["data"]))
            elif isinstance(val, list):
                found.extend(_extract_symbols(val))
        sym = _clean_text(payload.get("symbol")).upper()
        if sym:
            found.append({
                "symbol": sym,
                "stage": _clean_text(payload.get("asmSurvIndicator") or payload.get("gsmStage")),
                "desc": _clean_text(payload.get("survDesc") or payload.get("desc")),
            })
    elif isinstance(payload, list):
        for item in payload:
            found.extend(_extract_symbols(item))
    return found


def fetch_nse_surveillance(
    fetcher: NewsFetcher,
    *,
    now: datetime | None = None,
    meeting_days: int = 45,
) -> dict[str, Any]:
    """Best-effort fetch of NSE ASM/GSM surveillance lists and upcoming board meetings."""
    ref = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    today_ist = ref.astimezone(IST).date()
    end_ist = today_ist + timedelta(days=max(1, meeting_days))
    result: dict[str, Any] = {
        "fetched_at": ref.isoformat(),
        "asm_ok": False,
        "gsm_ok": False,
        "board_meetings_ok": False,
        "asm": [],
        "gsm": [],
        "board_meetings": [],
        "errors": [],
    }
    for key, url in (("asm", NSE_ASM_URL), ("gsm", NSE_GSM_URL)):
        try:
            data = json.loads(fetcher.get(url, "nse").decode("utf-8", errors="replace"))
            rows = _extract_symbols(data)
            result[key] = rows
            result[f"{key}_ok"] = True
        except (NewsReviewError, ValueError) as exc:
            result["errors"].append(f"{key}: {exc}")

    try:
        bm_url = NSE_BOARD_MEETINGS_URL.format(
            start=today_ist.strftime("%d-%m-%Y"),
            end=end_ist.strftime("%d-%m-%Y"),
        )
        bm_data = json.loads(fetcher.get(bm_url, "nse").decode("utf-8", errors="replace"))
        if isinstance(bm_data, list):
            result["board_meetings"] = [
                {
                    "symbol": _clean_text(row.get("bm_symbol") or row.get("symbol")).upper(),
                    "date": _clean_text(row.get("bm_date")),
                    "purpose": _clean_text(row.get("bm_purpose"))[:200],
                }
                for row in bm_data
                if isinstance(row, dict) and _clean_text(row.get("bm_symbol") or row.get("symbol"))
            ]
            result["board_meetings_ok"] = True
    except (NewsReviewError, ValueError) as exc:
        result["errors"].append(f"board_meetings: {exc}")
    return result


def surveillance_status(
    ticker: str,
    snapshot: Mapping[str, Any] | None,
    *,
    now: datetime | None = None,
    max_age_hours: float = DEFAULT_SURVEILLANCE_MAX_AGE_HOURS,
) -> dict[str, Any]:
    """Fail-closed ASM/GSM surveillance status for one ticker."""
    if not isinstance(snapshot, Mapping):
        return {"status": "UNVERIFIED", "detail": "Surveillance snapshot unavailable."}
    fetched_at = _parse_time(str(snapshot.get("fetched_at") or ""))
    ref = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if fetched_at is None or (ref - fetched_at).total_seconds() > max_age_hours * 3600:
        return {"status": "UNVERIFIED", "detail": "Surveillance snapshot missing timestamp or stale."}
    bare = nse_symbol(ticker)
    asm_ok = bool(snapshot.get("asm_ok"))
    gsm_ok = bool(snapshot.get("gsm_ok"))
    if asm_ok:
        for row in snapshot.get("asm") or ():
            if isinstance(row, Mapping) and str(row.get("symbol") or "").upper() == bare:
                return {"status": "FLAGGED_ASM", "detail": str(row.get("desc") or row.get("stage") or "ASM listed")}
    if gsm_ok:
        for row in snapshot.get("gsm") or ():
            if isinstance(row, Mapping) and str(row.get("symbol") or "").upper() == bare:
                return {"status": "FLAGGED_GSM", "detail": str(row.get("desc") or row.get("stage") or "GSM listed")}
    if not (asm_ok and gsm_ok):
        missing = [name for name, ok in (("ASM", asm_ok), ("GSM", gsm_ok)) if not ok]
        return {"status": "UNVERIFIED", "detail": f"Surveillance feed incomplete ({', '.join(missing)} unavailable)."}
    return {"status": "CLEAR", "detail": "Not present on fetched ASM/GSM lists."}


def nse_state_dir(paths: RuntimePaths | None = None) -> Path:
    return (paths or RUNTIME_PATHS).state_dir / "nse"


def load_cached_news_review(paths: RuntimePaths | None = None) -> dict[str, Any] | None:
    target = nse_state_dir(paths) / "latest_news_review.json"
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def load_cached_surveillance(paths: RuntimePaths | None = None) -> dict[str, Any] | None:
    target = nse_state_dir(paths) / "surveillance.json"
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def run_news_review(
    tickers: Sequence[str],
    *,
    paths: RuntimePaths | None = None,
    fetcher: NewsFetcher | None = None,
    asof: datetime | None = None,
    include_surveillance: bool = True,
    max_stocks: int = 15,
    now: datetime | None = None,
    ticker_names: Mapping[str, str] | None = None,
    sectors: Sequence[str] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Run advisory news/filing and surveillance checks and optionally persist atomically."""
    ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if asof is not None:
        if asof.tzinfo is None:
            raise ValueError("asof timestamp must be timezone-aware")
        end_utc = asof.astimezone(timezone.utc)
        live = False
    else:
        end_utc = ref_now
        live = True

    client = fetcher or HttpNewsFetcher()
    normalized: list[str] = []
    seen_syms: set[str] = set()
    for raw in tickers:
        canon = normalize_ticker(raw)
        if canon not in seen_syms:
            seen_syms.add(canon)
            normalized.append(canon)
    selected = normalized[: max(0, max_stocks)]

    surv_snap: dict[str, Any] | None
    if include_surveillance and live:
        surv_snap = fetch_nse_surveillance(client, now=ref_now)
        if persist:
            write_json_atomic(nse_state_dir(paths) / "surveillance.json", surv_snap)
    else:
        surv_snap = load_cached_surveillance(paths) if include_surveillance else None

    reviews: list[dict[str, Any]] = []
    names = ticker_names or {}
    in_play_sectors: list[str] = list(dict.fromkeys(s.upper() for s in (sectors or ())))

    for canon in selected:
        bare = nse_symbol(canon)
        sec = TICKER_TO_SECTOR.get(canon) or TICKER_TO_SECTOR.get(bare)
        if sec and sec not in in_play_sectors:
            in_play_sectors.append(sec)
        cname = names.get(canon) or names.get(bare) or ""
        snap = fetch_ticker_news(client, canon, company_name=cname, end_utc=end_utc, live=live)
        flags = evaluate_flags(snap, end_utc)
        verdict, summary = verdict_for(snap, flags)
        surv = surveillance_status(canon, surv_snap, now=ref_now)
        reviews.append(asdict(TickerNewsReview(
            ticker=canon,
            sector=sec,
            verdict=verdict,
            summary=summary,
            flags=[asdict(flag) for flag in flags],
            filings=snap.filings,
            headlines=snap.headlines,
            filings_ok=snap.filings_ok,
            headlines_ok=snap.headlines_ok,
            surveillance=surv,
            notes=snap.notes,
            fetched_at=ref_now.isoformat(),
            asof=end_utc.isoformat(),
        )))

    sector_headlines: dict[str, list[dict[str, Any]]] = {}
    for sec in in_play_sectors:
        query = SECTOR_QUERY.get(sec)
        if not query:
            continue
        try:
            sector_headlines[sec] = fetch_headlines(client, query, end_utc, live=live, label=sec)
        except NewsReviewError as exc:
            log.debug("Sector headline fetch failed for %s: %s", sec, exc)
            sector_headlines[sec] = []

    review_count = sum(1 for item in reviews if item["verdict"] == "REVIEW")
    surv_flagged = sum(
        1 for item in reviews if item["surveillance"]["status"] in ("FLAGGED_ASM", "FLAGGED_GSM")
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "AVAILABLE",
        "mode": "LIVE" if live else "ASOF_REPLAY",
        "fetched_at": ref_now.isoformat(),
        "asof": end_utc.isoformat(),
        "advisory_only": True,
        "summary": {
            "checked": len(reviews),
            "review_count": review_count,
            "pass_count": len(reviews) - review_count,
            "surveillance_flagged": surv_flagged,
            "surveillance_unverified": sum(
                1 for item in reviews if item["surveillance"]["status"] == "UNVERIFIED"
            ),
        },
        "surveillance_fetched_at": surv_snap.get("fetched_at") if surv_snap else None,
        "tickers": reviews,
        "sector_headlines": sector_headlines,
    }
    if persist:
        write_json_atomic(nse_state_dir(paths) / "latest_news_review.json", payload)
    return payload
