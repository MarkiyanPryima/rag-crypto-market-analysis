"""1-minute hourly aggregates; forecasts of movement size instead of a buy signal.

The direction forecast is dropped (it was hardly better than chance); the forecasts are
now the chance of an active period and of moderate / large moves, the volatility and its
80 % range. Targets get the volatility measured on 1-minute returns.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TS = sa.DateTime(timezone=True)
KINDS = "('active', 'move_moderate', 'move_large', 'volatility', 'range_80')"


def upgrade() -> None:
    op.create_table(
        "minute_stats",
        sa.Column("symbol", sa.Text, primary_key=True),
        sa.Column("ts", TS, primary_key=True),
        *[sa.Column(c, sa.Float) for c in (
            "ret_last_5m", "ret_last_15m", "ret_last_30m", "rv_1m_1h",
            "volume_share_last_15m", "taker_share_last_15m", "trades_share_last_15m",
        )],  # fmt: skip
        sa.Column("n_minutes", sa.Integer, nullable=False),
    )
    op.add_column("targets", sa.Column("minute_vol", sa.Float))
    op.execute("DELETE FROM forecasts")  # derived; rebuilt by `forecasting.train evaluate`
    op.drop_constraint("forecasts_kind_check", "forecasts", type_="check")
    op.create_check_constraint("forecasts_kind_check", "forecasts", f"kind IN {KINDS}")


def downgrade() -> None:
    op.execute("DELETE FROM forecasts")
    op.drop_constraint("forecasts_kind_check", "forecasts", type_="check")
    op.create_check_constraint(
        "forecasts_kind_check", "forecasts", "kind IN ('buy_signal', 'volatility')"
    )
    op.drop_column("targets", "minute_vol")
    op.drop_table("minute_stats")
