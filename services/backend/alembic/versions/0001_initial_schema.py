from pathlib import Path

from alembic import op

revision = "0001"
down_revision = None


def upgrade():
    sql = Path(__file__).with_suffix(".sql").read_text(encoding="utf-8")
    op.get_bind().exec_driver_sql(sql)


def downgrade():
    raise RuntimeError("Restore a database backup to roll back an immutable ledger.")
