"""add city, tier, lat, lon geo fields

Revision ID: 0002_city_geo_fields
Revises: 0001_initial_schema
Create Date: 2026-12-01 19:12:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_city_geo_fields"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "simulation_runs",
        sa.Column("city", sa.String(length=32), nullable=False, server_default="bengaluru"),
    )
    op.create_index("ix_simulation_runs_city", "simulation_runs", ["city"])
    op.add_column(
        "zone_metrics",
        sa.Column("tier", sa.String(length=48), nullable=False, server_default="CBD / Tech Corridor"),
    )
    op.add_column(
        "zone_metrics",
        sa.Column("lat", sa.Float(), nullable=False, server_default="12.9716"),
    )
    op.add_column(
        "zone_metrics",
        sa.Column("lon", sa.Float(), nullable=False, server_default="77.5946"),
    )
    op.add_column(
        "optimization_plans",
        sa.Column("city", sa.String(length=32), nullable=False, server_default="bengaluru"),
    )


def downgrade() -> None:
    op.drop_column("optimization_plans", "city")
    op.drop_column("zone_metrics", "lon")
    op.drop_column("zone_metrics", "lat")
    op.drop_column("zone_metrics", "tier")
    op.drop_index("ix_simulation_runs_city", table_name="simulation_runs")
    op.drop_column("simulation_runs", "city")
