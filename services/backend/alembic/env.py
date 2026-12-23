from alembic import context
from sqlalchemy import engine_from_config

with engine_from_config(context.config.get_section("alembic"), prefix="sqlalchemy.").begin() as connection:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()
