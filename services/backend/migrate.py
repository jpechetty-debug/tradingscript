"""Apply versioned migrations using the replay service's database URL."""

import os
from pathlib import Path

from alembic import command
from alembic.config import Config
import psycopg
from psycopg import sql

if __name__ == "__main__":
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent / "alembic"))
    url = os.environ["DATABASE_URL"].replace("postgresql://", "postgresql+psycopg://", 1)
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(config, "head")
    if password := os.getenv("REPLAY_APP_DB_PASSWORD"):
        with psycopg.connect(os.environ["DATABASE_URL"]) as db:
            if not db.execute("SELECT 1 FROM pg_roles WHERE rolname='replay_app'").fetchone():
                db.execute(sql.SQL("CREATE ROLE replay_app LOGIN PASSWORD {}").format(sql.Literal(password)))
            db.execute("GRANT USAGE ON SCHEMA public TO replay_app")
            db.execute("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO replay_app")
            tables = (
                "users,instruments,instrument_memberships,exchange_calendar,warmup_instrument_day,"
                "warmup_slot_volume,runs,index_observations,bars,setups,rule_rejections,"
                "ledger_events,simulated_fills,setup_projections,audit_summaries"
            )
            db.execute("GRANT SELECT, INSERT ON " + tables + " TO replay_app")
            db.execute("GRANT UPDATE ON runs, setup_projections TO replay_app")
