"""add shock_profile to simulation_runs

Revision ID: 0003_shock_profile
Revises: 0002_city_geo_fields
Create Date: 2026-12-01 20:06:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_shock_profile"
down_revision: str | None = "0002_city_geo_fields"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "simulation_runs",
        sa.Column("shock_profile", sa.String(length=24), nullable=False, server_default="uniform"),
    )


def downgrade() -> None:
    op.drop_column("simulation_runs", "shock_profile")
