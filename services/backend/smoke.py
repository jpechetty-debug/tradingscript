"""Exercise the same-origin browser terminal and compare its results with the persisted ledger."""

import json
import os
import subprocess

import psycopg
from playwright.sync_api import expect, sync_playwright

from .app.provider import SESSIONS


def stored_audit(run):
    query = """SELECT row_to_json(a)::text FROM (SELECT net_pnl_total::text AS net, fees_total::text AS fees,
               gross_pnl_total::text AS gross,resolved_count FROM audit_summaries WHERE run_id=%s
               ORDER BY revision DESC LIMIT 1) a"""
    if url := os.getenv("REPLAY_TEST_DATABASE_URL"):
        with psycopg.connect(url) as db:
            return json.loads(db.execute(query, (run,)).fetchone()[0])
    from uuid import UUID

    statement = query.replace("%s", f"'{UUID(run)}'")
    out = subprocess.check_output(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            "postgres",
            "-d",
            "nifty50",
            "-At",
            "-c",
            statement,
        ],
        text=True,
    )
    return json.loads(out)


def main():
    origin = os.getenv("REPLAY_ORIGIN", "http://localhost:3000")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("REPLAY_CHROME_PATH"))
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.add_init_script("""window.replaySockets=[]; window.WebSocket=class extends WebSocket {
          constructor(...args){super(...args);window.replaySockets.push(this)}
        }""")
        page.goto(origin)
        page.get_by_label("Email", exact=True).fill(os.getenv("LOCAL_OWNER_EMAIL", "trader@local.dev"))
        page.get_by_label("Password", exact=True).fill(os.getenv("LOCAL_OWNER_PASSWORD", "localdevpass"))
        page.get_by_role("button", name="Sign in").click()
        page.get_by_label("Synthetic session").select_option("orb_icicibank_t1_entry_stop")
        page.get_by_role("button", name="Create run").click()
        page.get_by_role("button", name="Resume").click()
        page.get_by_role("button", name="Pause", exact=True).click()
        expect(page.get_by_role("button", name="Resume")).to_be_visible()
        page.evaluate("window.replaySockets.at(-1).close()")
        page.wait_for_function("window.replaySockets.at(-1).readyState===1")
        page.get_by_role("button", name="Resume").click()
        expect(page.get_by_text("completed", exact=True)).to_be_visible(timeout=30000)
        expect(page.get_by_text("77 shares", exact=True)).to_be_visible()
        expect(page.locator(".chart canvas").first).to_be_visible()
        for width in (1440, 390):
            page.set_viewport_size({"width": width, "height": 900})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
                f"Horizontal overflow at {width}px"
            )
            expect(page.get_by_role("heading", name="Rule evidence")).to_be_visible()
        run = page.evaluate("sessionStorage.getItem('replay-run')")
        page.get_by_role("link", name="Audit", exact=True).click()
        sql = stored_audit(run)
        expect(page.get_by_test_id("net")).to_have_text("₹" + sql["net"])
        expect(page.get_by_text("₹" + sql["fees"], exact=True)).to_be_visible()
        expect(page.get_by_text("₹" + sql["gross"], exact=True)).to_be_visible()
        expect(page.get_by_text("1 / 1", exact=True)).to_be_visible()
        page.get_by_role("button", name="rejections").click()
        expect(page.get_by_text("No rule rejections in this run.")).to_be_visible()
        assert sql == {"net": "559.15", "gross": "662.50", "fees": "103.35", "resolved_count": 1}
        actual = page.request.get(origin + f"/api/v1/runs/{run}/export").body()
        assert actual == (SESSIONS / "orb_icicibank_t1_entry_stop.expected.json").read_bytes()
        assert not errors, errors
        browser.close()
        print("Browser smoke passed at 1440px and 390px. UI, PostgreSQL and canonical export agree.")


if __name__ == "__main__":
    main()
