from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings
from app.db.models import Base

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _build_engine() -> AsyncEngine:
    settings = get_settings()
    url = settings.database_url
    kwargs: dict = {"echo": False, "future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_pre_ping"] = True
        kwargs["pool_size"] = 10
        kwargs["max_overflow"] = 20
    return create_async_engine(url, **kwargs)


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = _build_engine()
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


def reset_db_globals() -> None:
    """Reset cached engine/session factory (useful when tests override DATABASE_URL)."""
    global _engine, _session_factory
    _engine = None
    _session_factory = None


def _ensure_city_geo_columns(sync_conn) -> None:
    """Idempotently add city/tier/lat/lon columns on existing databases."""
    inspector = inspect(sync_conn)
    migrations = [
        ("simulation_runs", "city", "VARCHAR(32) NOT NULL DEFAULT 'bengaluru'"),
        ("simulation_runs", "shock_profile", "VARCHAR(24) NOT NULL DEFAULT 'uniform'"),
        ("optimization_plans", "city", "VARCHAR(32) NOT NULL DEFAULT 'bengaluru'"),
        ("zone_metrics", "tier", "VARCHAR(48) NOT NULL DEFAULT 'CBD / Tech Corridor'"),
        ("zone_metrics", "lat", "FLOAT NOT NULL DEFAULT 12.9716"),
        ("zone_metrics", "lon", "FLOAT NOT NULL DEFAULT 77.5946"),
    ]
    for table_name, col_name, col_def in migrations:
        if table_name in inspector.get_table_names():
            existing = {col["name"] for col in inspector.get_columns(table_name)}
            if col_name not in existing:
                sync_conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}"))


async def init_db() -> None:
    """Create database tables if they do not yet exist and apply lightweight schema upgrades."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_city_geo_columns)


async def close_db() -> None:
    """Dispose database engine cleanly on shutdown."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an async SQLAlchemy session."""
    factory = get_session_factory()
    async with factory() as session:
        yield session
