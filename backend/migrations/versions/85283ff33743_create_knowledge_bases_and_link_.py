
"""create knowledge bases and link documents

Revision ID: 85283ff33743
Revises: 14159d94b339
Create Date: 2026-12-13 15:34:25.602395
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "85283ff33743"
down_revision: Union[str, Sequence[str], None] = "14159d94b339"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create knowledge bases and associate documents with them."""

    op.create_table(
        "knowledge_bases",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "id",
            name=op.f("pk_knowledge_bases"),
        ),
    )

    op.add_column(
        "documents",
        sa.Column("knowledge_base_id", sa.UUID(), nullable=True),
    )

    op.create_index(
        op.f("ix_documents_knowledge_base_id"),
        "documents",
        ["knowledge_base_id"],
        unique=False,
    )

    op.create_foreign_key(
        op.f("fk_documents_knowledge_base_id_knowledge_bases"),
        "documents",
        "knowledge_bases",
        ["knowledge_base_id"],
        ["id"],
        ondelete="RESTRICT",
    )


def downgrade() -> None:
    """Remove the knowledge base association."""

    op.drop_constraint(
        op.f("fk_documents_knowledge_base_id_knowledge_bases"),
        "documents",
        type_="foreignkey",
    )

    op.drop_index(
        op.f("ix_documents_knowledge_base_id"),
        table_name="documents",
    )

    op.drop_column("documents", "knowledge_base_id")

    op.drop_table("knowledge_bases")
