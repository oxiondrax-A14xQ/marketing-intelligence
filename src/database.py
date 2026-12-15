"""SQLAlchemy engine + small helpers shared by the pipeline and the API.

Using SQLAlchemy (instead of a raw psycopg connection) means the same
code works against Postgres (Docker Compose / production) or SQLite
(quick local testing) purely based on DATABASE_URL.
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import DATABASE_URL

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
        _engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
    return _engine


def read_sql(query: str, params: dict | None = None) -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(text(query), conn, params=params or {})


def write_df(df: pd.DataFrame, table: str, schema: str | None = None, if_exists: str = "replace") -> None:
    """Write a DataFrame to a table. For SQLite (no schema support) the
    schema is folded into the table name (schema__table)."""
    engine = get_engine()
    if engine.url.get_backend_name() == "sqlite" and schema:
        table_name = f"{schema}__{table}"
        schema = None
    else:
        table_name = table
    df.to_sql(table_name, engine, schema=schema, if_exists=if_exists, index=False)


def table_name(logical_name: str) -> str:
    """logical_name like 'analytics.weekly_marketing' -> resolves to the
    right physical name depending on backend (schema.table for Postgres,
    schema__table for SQLite)."""
    schema, _, table = logical_name.partition(".")
    engine = get_engine()
    if engine.url.get_backend_name() == "sqlite":
        return f"{schema}__{table}"
    return logical_name


def execute_script(sql_text: str) -> None:
    engine = get_engine()
    statements = [s.strip() for s in sql_text.split(";") if s.strip()]
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
