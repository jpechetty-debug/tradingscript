import ipaddress
import os
import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from services.backend.app import store
from services.backend.app.main import client_ip, create_app
from services.backend.app.provider import SESSIONS

ORIGIN = {"Origin": "http://localhost:3000"}


def test_proxy_peer_trust():
    nets = [ipaddress.ip_network("172.28.0.0/24")]
    assert client_ip("192.0.2.1", "203.0.113.1", nets) == "192.0.2.1"
    assert client_ip("172.28.0.3", "203.0.113.9, 192.0.2.1", nets) == "192.0.2.1"


@pytest.mark.parametrize(
    "env",
    [
        {"APP_ENV": "production", "SESSION_SECRET": "short"},
        {"LIVE_FEED_ENABLED": "true"},
        {"DEPLOYMENT_MODE": "historical_sim"},
        {"EXTERNAL_SHARING_ENABLED": "true"},
    ],
)
def test_unsafe_startup_refused(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError), TestClient(create_app()):
        pass


@pytest.fixture
def client(monkeypatch):
    url = os.getenv("REPLAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Requires a migrated disposable PostgreSQL database via REPLAY_TEST_DATABASE_URL")
    monkeypatch.setenv("DATABASE_URL", url)
    with TestClient(create_app(), headers=ORIGIN) as c:
        yield c


def login(c):
    return c.post(
        "/api/v1/auth/login",
        json=dict(
            email=os.getenv("LOCAL_OWNER_EMAIL", "trader@local.dev"),
            password=os.getenv("LOCAL_OWNER_PASSWORD", "localdevpass"),
        ),
    )


def test_private_origin_protection_and_throttle(client):
    data = {"email": "nonexistent", "password": "bad"}
    assert client.get("/api/v1/runs").status_code == 401
    assert (
        client.post("/api/v1/auth/login", headers={"origin": "https://invalid.example"}, json=data).status_code == 403
    )
    for _ in range(5):
        assert client.post("/api/v1/auth/login", json=data).status_code == 401
    assert client.post("/api/v1/auth/login", json=data).status_code == 429


def test_recovery_export_and_owner_scope(client):
    from starlette.websockets import WebSocketDisconnect

    assert login(client).status_code == 200
    run = client.post("/api/v1/runs", json={"dataset_name": "orb_icicibank_t1_entry_stop"}).json()["run_id"]
    path = f"/api/v1/runs/{run}"
    ws = f"/ws/runs/{run}"
    assert client.get(path + "/snapshot").json()["stream_cursor"] == 0
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(ws + "?after=0", headers={"origin": "http://wrong"}),
    ):
        pass
    with client.websocket_connect(ws + "?after=0") as stream:
        assert client.post(path + "/control/resume").status_code == 200
        first = stream.receive_json()
        assert first["type"] == "RUN_CONTROL"
    client.post(path + "/control/pause")
    snap = client.get(path + "/snapshot").json()
    assert snap["replay_state"] == "PAUSED"
    with client.websocket_connect(ws + f"?after={first['stream_seq']}") as stream:
        assert stream.receive_json()["stream_seq"] > first["stream_seq"]
    with client.websocket_connect(ws + "?after=999999999") as stream:
        assert stream.receive_json()["type"] == "CURSOR_EXPIRED"
    client.post(path + "/control/resume")
    for _ in range(200):
        snap = client.get(path + "/snapshot").json()
        if snap["replay_state"] == "COMPLETED":
            break
        time.sleep(0.05)
    assert snap["replay_state"] == "COMPLETED"
    assert client.get(path + "/export").content == (SESSIONS / "orb_icicibank_t1_entry_stop.expected.json").read_bytes()
    assert client.get(f"/api/v1/runs/{uuid4()}/snapshot").status_code == 404
    with store.connect() as db:
        other = db.execute(
            "INSERT INTO users(email,password_hash,role) VALUES(%s,'unused','owner') RETURNING user_id",
            (f"{uuid4()}@local.dev",),
        ).fetchone()["user_id"]
    client.cookies.clear()
    client.cookies.set("replay_session", client.app.state.signer.dumps(str(other)))
    assert client.get(path + "/snapshot").status_code == 404
    assert client.post(path + "/control/resume").status_code == 404
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(ws):
        pass
