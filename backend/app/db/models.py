from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base class."""


class SimulationRun(Base):
    """Persisted Monte Carlo simulation run metadata and city-level summary."""

    __tablename__ = "simulation_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    city: Mapped[str] = mapped_column(String(32), default="bengaluru", index=True)
    shock_profile: Mapped[str] = mapped_column(String(24), default="uniform")
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    num_paths: Mapped[int] = mapped_column(Integer, nullable=False)
    rain_severity: Mapped[float] = mapped_column(Float, nullable=False)
    surge_multiplier: Mapped[float] = mapped_column(Float, nullable=False)
    rider_dropout: Mapped[float] = mapped_column(Float, nullable=False)
    hour_of_day: Mapped[int] = mapped_column(Integer, nullable=False)
    sla_threshold_min: Mapped[float] = mapped_column(Float, nullable=False, default=15.0)
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=42)

    progress_pct: Mapped[float] = mapped_column(Float, default=0.0)
    completed_paths: Mapped[int] = mapped_column(Integer, default=0)
    engine_used: Mapped[str] = mapped_column(String(32), default="numba_parallel")
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)

    city_breach_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    city_eta_p10: Mapped[float | None] = mapped_column(Float, nullable=True)
    city_eta_p50: Mapped[float | None] = mapped_column(Float, nullable=True)
    city_eta_p90: Mapped[float | None] = mapped_column(Float, nullable=True)
    city_eta_p99: Mapped[float | None] = mapped_column(Float, nullable=True)
    city_eta_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    city_var_95: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_orders_simulated: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    zone_metrics: Mapped[list[ZoneMetric]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class ZoneMetric(Base):
    """Per-zone Monte Carlo outcome metrics for a simulation run."""

    __tablename__ = "zone_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("simulation_runs.id", ondelete="CASCADE"),
        index=True,
    )
    zone_id: Mapped[str] = mapped_column(String(16), nullable=False)
    zone_name: Mapped[str] = mapped_column(String(64), nullable=False)
    tier: Mapped[str] = mapped_column(String(48), nullable=False, default="CBD / Tech Corridor")
    lat: Mapped[float] = mapped_column(Float, nullable=False, default=12.9716)
    lon: Mapped[float] = mapped_column(Float, nullable=False, default=77.5946)
    x_km: Mapped[float] = mapped_column(Float, nullable=False)
    y_km: Mapped[float] = mapped_column(Float, nullable=False)
    active_riders: Mapped[int] = mapped_column(Integer, nullable=False)
    demand_rate: Mapped[float] = mapped_column(Float, nullable=False)
    breach_prob: Mapped[float] = mapped_column(Float, nullable=False)
    eta_p10: Mapped[float] = mapped_column(Float, nullable=False)
    eta_p50: Mapped[float] = mapped_column(Float, nullable=False)
    eta_p90: Mapped[float] = mapped_column(Float, nullable=False)
    eta_p99: Mapped[float] = mapped_column(Float, nullable=False)
    eta_mean: Mapped[float] = mapped_column(Float, nullable=False)
    var_95: Mapped[float] = mapped_column(Float, nullable=False)
    rider_utilization: Mapped[float] = mapped_column(Float, nullable=False)

    run: Mapped[SimulationRun] = relationship(back_populates="zone_metrics")


class OptimizationPlan(Base):
    """Persisted MILP rider rebalancing plan and before/after SLA comparison."""

    __tablename__ = "optimization_plans"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    run_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("simulation_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    city: Mapped[str] = mapped_column(String(32), default="bengaluru")
    max_moves: Mapped[int] = mapped_column(Integer, nullable=False)
    total_riders_moved: Mapped[int] = mapped_column(Integer, nullable=False)
    before_breach_prob: Mapped[float] = mapped_column(Float, nullable=False)
    after_breach_prob: Mapped[float] = mapped_column(Float, nullable=False)
    sla_reduction_pct: Mapped[float] = mapped_column(Float, nullable=False)
    before_expected_breaches: Mapped[float] = mapped_column(Float, nullable=False)
    after_expected_breaches: Mapped[float] = mapped_column(Float, nullable=False)
    solver_status: Mapped[str] = mapped_column(String(64), nullable=False)
    solve_time_ms: Mapped[float] = mapped_column(Float, nullable=False)
    moves_json: Mapped[list[dict]] = mapped_column(JSON, nullable=False)
    zone_comparison_json: Mapped[list[dict]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ModelRegistry(Base):
    """Metadata registry for trained and calibrated SLA surrogate models."""

    __tablename__ = "model_registry"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ece_before: Mapped[float] = mapped_column(Float, nullable=False)
    ece_after: Mapped[float] = mapped_column(Float, nullable=False)
    brier_score: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    pinball_loss: Mapped[float] = mapped_column(Float, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    metrics_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
