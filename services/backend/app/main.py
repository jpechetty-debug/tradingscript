"""Single-worker private synthetic replay service."""

import asyncio
import ipaddress
import logging
import os
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from secrets import token_urlsafe
from uuid import UUID

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from itsdangerous import BadSignature, URLSafeTimedSerializer
from pydantic import BaseModel, Field

from . import store
from .money import sizing
from .provider import SESSIONS, stamp
from .replay import Replay

log = logging.getLogger(__name__)
hasher = PasswordHasher()
COOKIE = "replay_session"


class Login(BaseModel):
    email: str = Field(max_length=255)
    password: str = Field(max_length=1024)


class CreateRun(BaseModel):
    dataset_name: str
    simulated_qty: int | None = Field(default=None, ge=1, le=1000000)


def client_ip(peer, forwarded, trusted):
    try:
        chain = [ipaddress.ip_address(s.strip()) for s in forwarded.split(",") if s.strip()]
        addr = ipaddress.ip_address(peer)
        while chain and any(addr in network for network in trusted):
            addr = chain.pop()
        return str(addr)
    except ValueError:
        return peer


def owner(scope):
    try:
        token = scope.cookies.get(COOKIE, "")
        return UUID(scope.app.state.signer.loads(token, max_age=12 * 3600))
    except (BadSignature, ValueError, TypeError):
        raise HTTPException(401, "Sign in to the private terminal")


def owned(db, run, user):
    row = db.execute("SELECT * FROM runs WHERE run_id=%s AND owner_id=%s", (run, user)).fetchone()
    if row is None:
        raise HTTPException(404, "Run unavailable")
    return row


class Worker:
    def __init__(self):
        self.cache = {}

    def advance(self, run):
        try:
            with store.connect() as db:
                store.lock(db, run)
                row = db.execute("SELECT * FROM runs WHERE run_id=%s", (run,)).fetchone()
                if row["replay_state"] != "RUNNING":
                    self.cache.pop(run, None)
                    return False
                cfg = row["config_json"]
                cached = self.cache.get(run)
                if cached is None or cached[0] != cfg["step"]:
                    engine = Replay(SESSIONS / (row["dataset_name"] + ".jsonl"), cfg["qty"])
                    if engine.manifest["dataset_hash"] != row["dataset_hash"]:
                        raise ValueError("Replay input changed since run creation")
                    steps = engine.steps()
                    for _ in range(cfg["step"]):
                        next(steps)
                else:
                    _, engine, steps = cached
                old, pos, done = store.counts(engine), cfg["step"], False
                for _ in range(8):
                    if next(steps, False) is False:
                        done = True
                        break
                    pos += 1
                store.checkpoint(db, run, engine, old, cfg, pos, done)
                if done:
                    self.cache.pop(run, None)
                else:
                    self.cache[run] = pos, engine, steps
            return not done
        except Exception:
            self.cache.pop(run, None)
            raise


def create_app():
    tasks = {}
    worker = Worker()

    async def play(run):
        try:
            while True:
                if await asyncio.to_thread(worker.advance, run):
                    await asyncio.sleep(0.05)
                    continue
                # Resume can arrive while the worker is returning a paused checkpoint.
                with store.connect() as db:
                    state = db.execute("SELECT replay_state FROM runs WHERE run_id=%s", (run,)).fetchone()
                if state["replay_state"] != "RUNNING":
                    break
        except Exception:
            log.exception("Replay checkpoint failed for %s", run)
            with store.connect() as db:
                store.lock(db, run)
                row = db.execute("SELECT * FROM runs WHERE run_id=%s", (run,)).fetchone()
                if row["replay_state"] == "RUNNING":
                    store.control(db, run, row, "PAUSED")
        finally:
            tasks.pop(run, None)

    def start(run):
        if run not in tasks:
            tasks[run] = asyncio.create_task(play(run))

    @asynccontextmanager
    async def lifespan(app):
        env = os.getenv("APP_ENV", "local")
        secret = os.getenv("SESSION_SECRET", "local-dev-change-me")
        password = os.getenv("LOCAL_OWNER_PASSWORD", "localdevpass")
        if env != "local" and (len(secret) < 32 or secret == "local-dev-change-me" or password == "localdevpass"):
            raise RuntimeError("Configure a strong session secret and private owner password")
        if os.getenv("DEPLOYMENT_MODE", "synthetic_replay") != "synthetic_replay" or any(
            os.getenv(k, "false").lower() != "false" for k in ("EXTERNAL_SHARING_ENABLED", "LIVE_FEED_ENABLED")
        ):
            raise RuntimeError("This service supports private synthetic replay only")
        app.state.signer = URLSafeTimedSerializer(
            secret if secret != "local-dev-change-me" else token_urlsafe(32), salt="replay-owner"
        )
        app.state.secure = env != "local"
        app.state.origins = {s.strip() for s in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")}
        app.state.trusted = [
            ipaddress.ip_network(s.strip())
            for s in os.getenv("TRUSTED_PROXY_IPS", "172.28.0.0/24,127.0.0.1/32").split(",")
        ]
        rate = re.fullmatch(r"([1-9]\d*)/minute", os.getenv("LOGIN_RATE_LIMIT", "5/minute"))
        if not rate:
            raise RuntimeError("Expected LOGIN_RATE_LIMIT as positive count/minute")
        app.state.limit = int(rate[1])
        app.state.dummy = hasher.hash(token_urlsafe())
        with store.connect() as db:
            email = os.getenv("LOCAL_OWNER_EMAIL", "trader@local.dev")
            db.execute(
                "INSERT INTO users(email,password_hash,role) VALUES (%s,%s,'owner') ON CONFLICT(email) DO NOTHING",
                (email, hasher.hash(password)),
            )
            runs = db.execute("SELECT run_id FROM runs WHERE replay_state='RUNNING'").fetchall()
        for row in runs:
            start(row["run_id"])
        yield
        for task in list(tasks.values()):
            task.cancel()
        await asyncio.gather(*list(tasks.values()), return_exceptions=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    attempts = defaultdict(deque)

    @app.middleware("http")
    async def check_origin(request: Request, call_next):
        if (
            request.method in {"POST", "PUT", "PATCH", "DELETE"}
            and request.headers.get("origin") not in app.state.origins
        ):
            return Response(status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/api/v1/auth/login")
    async def login(body: Login, request: Request, response: Response):
        addr = client_ip(request.client.host, request.headers.get("x-forwarded-for", ""), app.state.trusted)
        now = time.monotonic()
        for key in list(attempts):
            while attempts[key] and attempts[key][0] <= now - 60:
                attempts[key].popleft()
            if not attempts[key]:
                del attempts[key]
        if len(attempts[addr]) >= app.state.limit:
            raise HTTPException(429, "Login rate limit reached")
        attempts[addr].append(now)
        with store.connect() as db:
            row = db.execute("SELECT user_id,password_hash FROM users WHERE email=%s", (body.email,)).fetchone()
        try:
            await asyncio.to_thread(hasher.verify, row["password_hash"] if row else app.state.dummy, body.password)
        except VerificationError:
            raise HTTPException(401, "Invalid sign-in details")
        if not row:
            raise HTTPException(401, "Invalid sign-in details")
        response.set_cookie(
            COOKIE,
            app.state.signer.dumps(str(row["user_id"])),
            max_age=43200,
            httponly=True,
            secure=app.state.secure,
            samesite="lax",
        )
        return {"authenticated": True}

    @app.post("/api/v1/auth/logout")
    def logout(response: Response):
        response.delete_cookie(COOKIE, httponly=True, secure=app.state.secure, samesite="lax")
        return {"authenticated": False}

    @app.get("/api/v1/runs")
    def list_runs(request: Request):
        user = owner(request)
        with store.connect() as db:
            rows = db.execute(
                "SELECT run_id,dataset_name,replay_state FROM runs WHERE owner_id=%s ORDER BY created_at DESC", (user,)
            ).fetchall()
        return {"runs": rows, "datasets": sorted(p.stem for p in SESSIONS.glob("*.jsonl"))}

    @app.post("/api/v1/runs", status_code=201)
    def create(body: CreateRun, request: Request):
        user = owner(request)
        files = {p.stem: p for p in SESSIONS.glob("*.jsonl")}
        if body.dataset_name not in files:
            raise HTTPException(422, "Unknown synthetic fixture")
        with store.connect() as db:
            run = store.new_run(db, user, Replay(files[body.dataset_name], body.simulated_qty))
        return {"run_id": run}

    @app.post("/api/v1/runs/{run}/control/{action}")
    async def control(run: UUID, action: str, request: Request):
        user = owner(request)
        if action not in ("pause", "resume"):
            raise HTTPException(422, "Unknown replay action")
        target = "PAUSED" if action == "pause" else "RUNNING"
        with store.connect() as db:
            store.lock(db, run)
            row = owned(db, run, user)
            if row["replay_state"] != "COMPLETED" and row["replay_state"] != target:
                store.control(db, run, row, target)
            else:
                target = row["replay_state"]
        if target == "RUNNING":
            start(run)
        return {"replay_state": target}

    def read(run, request):
        with store.connect() as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            return store.snapshot(db, owned(db, run, owner(request)))

    @app.get("/api/v1/runs/{run}/snapshot")
    def snapshot(run: UUID, request: Request):
        return read(run, request)

    @app.get("/api/v1/runs/{run}/export")
    def export(run: UUID, request: Request):
        import json

        return Response(
            json.dumps(read(run, request)["canonical"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            + "\n",
            media_type="application/json",
        )

    @app.post("/api/v1/calculator")
    def calculate(body: dict, request: Request):
        owner(request)
        try:
            if any(isinstance(v, float) for v in body.values()):
                raise ValueError("Use decimal strings")
            return sizing(**body)
        except (ValueError, TypeError, ArithmeticError) as e:
            raise HTTPException(422, "Invalid sizing inputs") from e

    @app.websocket("/ws/runs/{run}")
    async def stream(ws: WebSocket, run: UUID, after: int = 0):
        if ws.headers.get("origin") not in app.state.origins:
            await ws.close(code=1008)
            return
        try:
            user = owner(ws)
            with store.connect() as db:
                owned(db, run, user)
        except HTTPException:
            await ws.close(code=1008)
            return
        await ws.accept()
        prices = {}
        try:
            while True:
                with store.connect() as db:
                    db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                    row = owned(db, run, user)
                    current = db.execute(
                        "SELECT COALESCE(MAX(stream_seq),0) AS n FROM ledger_events WHERE run_id=%s", (run,)
                    ).fetchone()["n"]
                    expired = after < row["pruned_through_seq"] or after > current
                    events = (
                        db.execute(
                            "SELECT * FROM ledger_events WHERE run_id=%s AND stream_seq>%s ORDER BY stream_seq LIMIT 200",
                            (run, after),
                        ).fetchall()
                        if not expired
                        else []
                    )
                base = dict(run_id=str(run), stream_seq=None, event_id=None, exchange_ts_utc=None)
                if expired:
                    await ws.send_json(
                        base
                        | dict(
                            type="CURSOR_EXPIRED",
                            payload=dict(action="RESYNC_SNAPSHOT", pruned_through_seq=row["pruned_through_seq"]),
                        )
                    )
                    await ws.close()
                    return
                for e in events:
                    await ws.send_json(
                        dict(
                            run_id=str(run),
                            stream_seq=e["stream_seq"],
                            event_id=str(e["event_id"]),
                            exchange_ts_utc=stamp(e["exchange_ts_utc"]),
                            type=e["event_type"],
                            payload=e["payload_json"],
                        )
                    )
                    after = e["stream_seq"]
                for i, p in row["config_json"]["prices"].items():
                    if prices.get(i) != p:
                        await ws.send_json(
                            base
                            | dict(
                                type="PRICE_UPDATE",
                                exchange_ts_utc=row["config_json"]
                                .get("price_times", {})
                                .get(i, row["config_json"]["clock"]),
                                payload=dict(instrument_id=i, ltp=p, vwap=row["config_json"].get("vwaps", {}).get(i)),
                            )
                        )
                prices = row["config_json"]["prices"]
                try:
                    message = await asyncio.wait_for(ws.receive(), timeout=0.1)
                    if message["type"] == "websocket.disconnect":
                        return
                except TimeoutError:
                    pass
        except WebSocketDisconnect:
            return

    return app


app = create_app()
