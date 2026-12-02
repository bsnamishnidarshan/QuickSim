"""initial quicksim schema

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-01 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "simulation_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("num_paths", sa.Integer(), nullable=False),
        sa.Column("rain_severity", sa.Float(), nullable=False),
        sa.Column("surge_multiplier", sa.Float(), nullable=False),
        sa.Column("rider_dropout", sa.Float(), nullable=False),
        sa.Column("hour_of_day", sa.Integer(), nullable=False),
        sa.Column("sla_threshold_min", sa.Float(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("progress_pct", sa.Float(), nullable=False),
        sa.Column("completed_paths", sa.Integer(), nullable=False),
        sa.Column("engine_used", sa.String(length=32), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        sa.Column("city_breach_prob", sa.Float(), nullable=True),
        sa.Column("city_eta_p10", sa.Float(), nullable=True),
        sa.Column("city_eta_p50", sa.Float(), nullable=True),
        sa.Column("city_eta_p90", sa.Float(), nullable=True),
        sa.Column("city_eta_p99", sa.Float(), nullable=True),
        sa.Column("city_eta_mean", sa.Float(), nullable=True),
        sa.Column("city_var_95", sa.Float(), nullable=True),
        sa.Column("total_orders_simulated", sa.Integer(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_simulation_runs_status", "simulation_runs", ["status"])

    op.create_table(
        "zone_metrics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("zone_id", sa.String(length=16), nullable=False),
        sa.Column("zone_name", sa.String(length=64), nullable=False),
        sa.Column("x_km", sa.Float(), nullable=False),
        sa.Column("y_km", sa.Float(), nullable=False),
        sa.Column("active_riders", sa.Integer(), nullable=False),
        sa.Column("demand_rate", sa.Float(), nullable=False),
        sa.Column("breach_prob", sa.Float(), nullable=False),
        sa.Column("eta_p10", sa.Float(), nullable=False),
        sa.Column("eta_p50", sa.Float(), nullable=False),
        sa.Column("eta_p90", sa.Float(), nullable=False),
        sa.Column("eta_p99", sa.Float(), nullable=False),
        sa.Column("eta_mean", sa.Float(), nullable=False),
        sa.Column("var_95", sa.Float(), nullable=False),
        sa.Column("rider_utilization", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["simulation_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_zone_metrics_run_id", "zone_metrics", ["run_id"])

    op.create_table(
        "optimization_plans",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("max_moves", sa.Integer(), nullable=False),
        sa.Column("total_riders_moved", sa.Integer(), nullable=False),
        sa.Column("before_breach_prob", sa.Float(), nullable=False),
        sa.Column("after_breach_prob", sa.Float(), nullable=False),
        sa.Column("sla_reduction_pct", sa.Float(), nullable=False),
        sa.Column("before_expected_breaches", sa.Float(), nullable=False),
        sa.Column("after_expected_breaches", sa.Float(), nullable=False),
        sa.Column("solver_status", sa.String(length=64), nullable=False),
        sa.Column("solve_time_ms", sa.Float(), nullable=False),
        sa.Column("moves_json", sa.JSON(), nullable=False),
        sa.Column("zone_comparison_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["simulation_runs.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_optimization_plans_run_id", "optimization_plans", ["run_id"])

    op.create_table(
        "model_registry",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("model_name", sa.String(length=64), nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("mlflow_run_id", sa.String(length=64), nullable=True),
        sa.Column("ece_before", sa.Float(), nullable=False),
        sa.Column("ece_after", sa.Float(), nullable=False),
        sa.Column("brier_score", sa.Float(), nullable=False),
        sa.Column("rmse", sa.Float(), nullable=False),
        sa.Column("pinball_loss", sa.Float(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("model_registry")
    op.drop_index("ix_optimization_plans_run_id", table_name="optimization_plans")
    op.drop_table("optimization_plans")
    op.drop_index("ix_zone_metrics_run_id", table_name="zone_metrics")
    op.drop_table("zone_metrics")
    op.drop_index("ix_simulation_runs_status", table_name="simulation_runs")
    op.drop_table("simulation_runs")
