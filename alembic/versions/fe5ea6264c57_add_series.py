"""add series

Revision ID: fe5ea6264c57
Revises: d9c802c91f9c
Create Date: 2026-10-20 12:00:00.000000

"""
from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = 'fe5ea6264c57'
down_revision: str | Sequence[str] | None = 'd9c802c91f9c'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('series',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('owner_telegram_id', sa.BigInteger(), nullable=False),
    sa.Column('title', sa.String(length=255), nullable=False),
    sa.Column('reminder_offset_minutes', sa.Integer(), nullable=True),
    sa.Column('freq', sa.String(length=16), nullable=False),
    sa.Column('interval', sa.Integer(), nullable=False),
    sa.Column('anchor_starts_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('active', sa.Boolean(), nullable=False),
    sa.Column('materialized_until', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['owner_telegram_id'], ['users.telegram_id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_series_owner_telegram_id'), 'series',
                    ['owner_telegram_id'], unique=False)
    with op.batch_alter_table('events', recreate='auto') as batch_op:
        batch_op.add_column(sa.Column('series_id', sa.Integer(), nullable=True))
        batch_op.create_foreign_key('fk_events_series_id', 'series',
                                    ['series_id'], ['id'])
    op.create_index(op.f('ix_events_series_id'), 'events', ['series_id'],
                    unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_events_series_id'), table_name='events')
    with op.batch_alter_table('events', recreate='auto') as batch_op:
        batch_op.drop_constraint('fk_events_series_id', type_='foreignkey')
        batch_op.drop_column('series_id')
    op.drop_index(op.f('ix_series_owner_telegram_id'), table_name='series')
    op.drop_table('series')
