"""Smoke tests against a live Postgres; skipped when the database is unreachable."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from kobalos.db import get_engine


@pytest.fixture(scope="module")
def conn():
    try:
        with get_engine().connect() as conn:
            yield conn
    except OperationalError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"database not reachable: {exc}")


def test_pgvector_extension_installed(conn) -> None:
    ext = conn.execute(text("select extname from pg_extension where extname = 'vector'")).scalar()
    assert ext == "vector", "run `uv run alembic upgrade head` first"


def test_embeddings_table_exists(conn) -> None:
    assert conn.execute(text("select to_regclass('embeddings')")).scalar() == "embeddings"
