"""Compare the persisted normalized ledger with every golden, including a worker restart."""

import json
import os
from uuid import uuid4

import pytest

from services.backend.app import store
from services.backend.app.main import Worker
from services.backend.app.provider import SESSIONS
from services.backend.app.replay import Replay


@pytest.mark.parametrize("expected", sorted(SESSIONS.glob("*.expected.json")), ids=lambda p: p.name)
def test_persisted_export_after_restart(expected, monkeypatch):
    url = os.getenv("REPLAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set REPLAY_TEST_DATABASE_URL to a migrated disposable database")
    monkeypatch.setenv("DATABASE_URL", url)
    name, *variant = expected.name.removesuffix(".expected.json").split(".")
    r = Replay(SESSIONS / (name + ".jsonl"), int(variant[0][3:]) if variant else None)
    with store.connect() as db:
        owner = store.insert(
            db, "users", dict(email=f"{uuid4()}@local.dev", password_hash="unused", role="owner"), "RETURNING user_id"
        ).fetchone()["user_id"]
        run = store.new_run(db, owner, r)
        row = db.execute("SELECT * FROM runs WHERE run_id=%s", (run,)).fetchone()
        store.control(db, run, row, "RUNNING")
    first = Worker()
    assert first.advance(run)
    recovered = Worker()
    assert recovered.advance(run)
    assert first.advance(run)
    while recovered.advance(run):
        pass
    with store.connect() as db:
        row = db.execute("SELECT * FROM runs WHERE run_id=%s", (run,)).fetchone()
        assert row["replay_state"] == "COMPLETED"
        snapshot = store.snapshot(db, row)
    export = json.dumps(snapshot["canonical"], sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
    assert export.encode("utf-8") == expected.read_bytes()
