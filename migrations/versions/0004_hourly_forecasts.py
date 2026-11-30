"""Hourly short-horizon forecasting: features, targets and forecasts keyed by hour.

The daily 7-day forecast is replaced by forecasts made every hour for the next 1, 4
and 24 hours. All three tables hold derived data only (rebuilt by
`forecasting.features build` and `forecasting.train evaluate`), so they are recreated.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    for table in ("forecasts", "targets", "features"):
        op.drop_table(table)
    op.create_table(
        "features",
        sa.Column("symbol", sa.Text, primary_key=True),
        sa.Column("ts", TS, primary_key=True),
        sa.Column("features", pg.JSONB, nullable=False),
    )
    op.create_table(
        "targets",
        sa.Column("symbol", sa.Text, primary_key=True),
        sa.Column("ts", TS, primary_key=True),
        sa.Column("horizon_h", sa.Integer, primary_key=True),
        sa.Column("return_pct", sa.Float),
        sa.Column("realized_vol", sa.Float),
    )
    op.create_table(
        "forecasts",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("symbol", sa.Text, nullable=False),
        sa.Column("ts", TS, nullable=False),
        sa.Column("horizon_h", sa.Integer, nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("value", sa.Float, nullable=False),
        sa.Column("contributions", pg.JSONB, nullable=False, server_default="{}"),
        sa.Column("model_version", sa.Text, nullable=False),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("kind IN ('buy_signal', 'volatility')", name="forecasts_kind_check"),
        sa.UniqueConstraint(
            "symbol", "ts", "horizon_h", "kind", "model_version", name="forecasts_unique_key"
        ),
    )
    op.create_index("ix_forecasts_lookup", "forecasts", ["symbol", "kind", "horizon_h", "ts"])


def downgrade() -> None:
    for table in ("forecasts", "targets", "features"):
        op.drop_table(table)
    op.create_table(
        "features",
        sa.Column("symbol", sa.Text, primary_key=True),
        sa.Column("date", sa.Date, primary_key=True),
        sa.Column("features", pg.JSONB, nullable=False),
    )
    op.create_table(
        "targets",
        sa.Column("symbol", sa.Text, primary_key=True),
        sa.Column("date", sa.Date, primary_key=True),
        sa.Column("return_7d_pct", sa.Float),
        sa.Column("realized_vol_next_day", sa.Float),
    )
    op.create_table(
        "forecasts",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("symbol", sa.Text, nullable=False),
        sa.Column("date", sa.Date, nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("value", sa.Float, nullable=False),
        sa.Column("contributions", pg.JSONB, nullable=False, server_default="{}"),
        sa.Column("model_version", sa.Text, nullable=False),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("kind IN ('buy_signal', 'volatility')", name="forecasts_kind_check"),
        sa.UniqueConstraint("symbol", "date", "kind", "model_version", name="forecasts_unique_key"),
    )
