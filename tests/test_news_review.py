from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from core.news_review import (
    NewsReviewError,
    SECTOR_QUERY,
    evaluate_flags,
    fetch_nse_surveillance,
    fetch_ticker_news,
    parse_gnews_rss,
    parse_nse_announcements,
    run_news_review,
    surveillance_status,
    verdict_for,
)
from core.runtime_paths import RuntimePaths
from core.universe import SECTORS
import server


class FakeFetcher:
    def __init__(self, responses: dict[str, bytes | Exception]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str]] = []

    def get(self, url: str, kind: str = "rss") -> bytes:
        self.calls.append((url, kind))
        for needle, value in self.responses.items():
            if needle in url:
                if isinstance(value, Exception):
                    raise value
                return value
        raise NewsReviewError(f"No mock configured for {url}")


def _rss(items: list[tuple[str, str, str]]) -> bytes:
    body = "".join(
        f"<item><title>{title}</title><pubDate>{pub}</pubDate>"
        f"<link>https://example.com/{idx}</link><source>{src}</source></item>"
        for idx, (title, pub, src) in enumerate(items)
    )
    return f"<rss><channel>{body}</channel></rss>".encode("utf-8")


def test_sector_queries_cover_all_universe_sectors() -> None:
    assert set(SECTORS.keys()).issubset(SECTOR_QUERY.keys())


def test_xml_rejects_doctype_entity() -> None:
    evil = b"<!DOCTYPE foo [<!ENTITY xxe 'boom'>]><rss><channel></channel></rss>"
    try:
        parse_gnews_rss(evil, "TEST")
    except NewsReviewError as exc:
        assert "DTD/ENTITY" in str(exc)
    else:
        raise AssertionError("Expected XML DTD rejection")


def test_parse_nse_announcements_filters_routine_and_classifies_red_flags() -> None:
    now = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    raw = json.dumps([
        {
            "symbol": "RELIANCE",
            "seq_id": "1",
            "desc": "Closure of Trading Window",
            "attchmntText": "Routine window closure",
            "an_dt": "09-Dec-2026 12:00:00",
        },
        {
            "symbol": "RELIANCE",
            "seq_id": "2",
            "desc": "Allotment of ESOP shares",
            "attchmntText": "Employee stock option allotment",
            "an_dt": "08-Dec-2026 12:00:00",
        },
        {
            "symbol": "RELIANCE",
            "seq_id": "3",
            "desc": "Action(s) taken or orders passed",
            "attchmntText": "SEBI order and penalty imposed",
            "an_dt": "07-Dec-2026 12:00:00",
        },
        {
            "symbol": "RELIANCE",
            "seq_id": "4",
            "desc": "Future filing after asof",
            "attchmntText": "SEBI notice",
            "an_dt": "15-Dec-2026 12:00:00",
        },
    ]).encode("utf-8")

    parsed = parse_nse_announcements(raw, "RELIANCE.NS")
    assert parsed[0]["routine"] is True
    assert "regulatory" in parsed[2]["tags"]

    fetcher = FakeFetcher({
        "corporate-announcements": raw,
        "news.google.com": _rss([
            ("Reliance share price today live", "Wed, 09 Dec 2026 08:00:00 GMT", "SEO"),
            ("Reliance Q2 order win worth Rs 500 crore", "Tue, 08 Dec 2026 08:00:00 GMT", "Mint"),
            ("Reliance future fraud probe", "Mon, 14 Dec 2026 08:00:00 GMT", "FuturePaper"),
        ]),
    })
    snap = fetch_ticker_news(fetcher, "RELIANCE.NS", end_utc=now, live=False)
    assert all("Future" not in f["subject"] for f in snap.filings)
    assert all("future" not in h["title"] for h in snap.headlines)
    assert all("share price today" not in h["title"] for h in snap.headlines)

    flags = evaluate_flags(snap, now)
    assert flags[0].level == "red"
    assert "regulatory" in flags[0].text
    verdict, summary = verdict_for(snap, flags)
    assert verdict == "REVIEW"
    assert "Red flag" in summary


def test_feeds_down_fails_closed_to_review() -> None:
    now = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    fetcher = FakeFetcher({})
    snap = fetch_ticker_news(fetcher, "TCS.NS", end_utc=now, live=True)
    verdict, summary = verdict_for(snap, evaluate_flags(snap, now))
    assert verdict == "REVIEW"
    assert "did not answer" in summary


def test_surveillance_status_is_fail_closed() -> None:
    now = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    assert surveillance_status("TCS.NS", None, now=now)["status"] == "UNVERIFIED"

    stale = {"fetched_at": (now - timedelta(hours=40)).isoformat(), "asm_ok": True, "gsm_ok": True, "asm": [], "gsm": []}
    assert surveillance_status("TCS.NS", stale, now=now)["status"] == "UNVERIFIED"

    partial = {"fetched_at": now.isoformat(), "asm_ok": True, "gsm_ok": False, "asm": [], "gsm": []}
    assert surveillance_status("TCS.NS", partial, now=now)["status"] == "UNVERIFIED"

    flagged_asm = {
        "fetched_at": now.isoformat(),
        "asm_ok": True,
        "gsm_ok": True,
        "asm": [{"symbol": "TCS", "desc": "LT-ASM Stage 1"}],
        "gsm": [],
    }
    assert surveillance_status("TCS.NS", flagged_asm, now=now)["status"] == "FLAGGED_ASM"

    clear = {"fetched_at": now.isoformat(), "asm_ok": True, "gsm_ok": True, "asm": [], "gsm": []}
    assert surveillance_status("TCS.NS", clear, now=now)["status"] == "CLEAR"


def test_run_news_review_persists_and_server_api_serves_cached_and_refresh(tmp_path: Path, monkeypatch: Any) -> None:
    now = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    paths = RuntimePaths.discover(tmp_path)
    fetcher = FakeFetcher({
        "reportASM": json.dumps({"longterm": {"data": [{"symbol": "INFY", "survDesc": "ASM Stage 1"}]}}).encode(),
        "reportGSM": json.dumps({"data": []}).encode(),
        "corporate-board-meetings": json.dumps([]).encode(),
        "corporate-announcements": json.dumps([]).encode(),
        "news.google.com": _rss([("TCS expands cloud deal", "Wed, 09 Dec 2026 08:00:00 GMT", "ET")]),
    })
    surv = fetch_nse_surveillance(fetcher, now=now)
    assert surv["asm_ok"] and surv["gsm_ok"]

    monkeypatch.setenv("API_KEY", "unit-test-secret-key")
    app = server.create_app(paths=paths, auto_scan=False)
    headers = {"X-API-Key": "unit-test-secret-key"}
    with TestClient(app) as client:
        assert client.get("/api/news").status_code == 401
        missing = client.get("/api/news", headers=headers)
        assert missing.status_code == 200
        assert missing.json()["status"] == "UNAVAILABLE"

        report = run_news_review(["TCS.NS", "INFY.NS"], paths=paths, fetcher=fetcher, now=now, persist=True)
        assert report["summary"]["checked"] == 2
        assert report["summary"]["surveillance_flagged"] == 1
        assert report["summary"]["pass_count"] == 2

        cached = client.get("/api/news", headers=headers)
        assert cached.status_code == 200
        assert cached.json()["status"] == "AVAILABLE"
        assert cached.json()["summary"]["surveillance_flagged"] == 1

        with patch("server.run_news_review", return_value=report) as mocked:
            refreshed = client.post("/api/news/refresh", headers=headers, json={"tickers": ["TCS.NS"]})
            assert refreshed.status_code == 200
            mocked.assert_called_once()
