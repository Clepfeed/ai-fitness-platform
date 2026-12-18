"""add exercise movement patterns and desc_source

Revision ID: 7c1f0a2b9d4e
Revises: 5be46a8d2e60
Create Date: 2026-12-07 10:00:00.000000

Этап 5: нормализованная таблица предсказанных паттернов движения и
источник описания упражнения.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7c1f0a2b9d4e'
down_revision: Union[str, Sequence[str], None] = '5be46a8d2e60'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        'exercises',
        sa.Column('desc_source', sa.String(length=50), nullable=True),
    )

    op.create_table(
        'exercise_movement_patterns',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('exercise_id', sa.Integer(), nullable=False),
        sa.Column('pattern', sa.String(length=50), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=False),
        sa.Column(
            'is_verified',
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column('model_version', sa.String(length=100), nullable=False),
        sa.ForeignKeyConstraint(
            ['exercise_id'], ['exercises.id'], ondelete='CASCADE'
        ),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(
        op.f('ix_exercise_movement_patterns_exercise_id'),
        'exercise_movement_patterns',
        ['exercise_id'],
        unique=False,
    )
    op.create_index(
        op.f('ix_exercise_movement_patterns_pattern'),
        'exercise_movement_patterns',
        ['pattern'],
        unique=False,
    )
    op.create_index(
        'uq_exercise_movement_pattern',
        'exercise_movement_patterns',
        ['exercise_id', 'pattern'],
        unique=True,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        'uq_exercise_movement_pattern', table_name='exercise_movement_patterns'
    )
    op.drop_index(
        op.f('ix_exercise_movement_patterns_pattern'),
        table_name='exercise_movement_patterns',
    )
    op.drop_index(
        op.f('ix_exercise_movement_patterns_exercise_id'),
        table_name='exercise_movement_patterns',
    )
    op.drop_table('exercise_movement_patterns')
    op.drop_column('exercises', 'desc_source')
