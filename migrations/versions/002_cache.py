"""Enforce one live document per key and allow deterministic-only math verification."""

from alembic import op

revision = "002"
down_revision = "001"


def upgrade():
    op.execute("""CREATE UNIQUE INDEX uq_active_document ON documents
                  (tenant_id, logical_doc_key) WHERE status='ACTIVE'""")
    op.alter_column("claims", "nli_score", nullable=True)
    op.create_check_constraint(
        "claim_score_or_math",
        "claims",
        "nli_score IS NOT NULL OR (math_verified IS TRUE AND jsonb_typeof(calculation_json) IS NOT DISTINCT FROM 'object')",
    )
    op.execute("""CREATE UNIQUE INDEX uq_live_support ON dependency_edges
                  (tenant_id, source_type, source_id, target_type, target_id, edge_type)
                  WHERE invalid_at IS NULL AND edge_type IN ('SUPPORTS','DERIVED_FROM')""")


def downgrade():
    # Refuse a lossy downgrade when arithmetic-only records exist.
    op.alter_column("claims", "nli_score", nullable=False)
    op.drop_constraint("claim_score_or_math", "claims", type_="check")
    op.drop_index("uq_live_support", table_name="dependency_edges")
    op.drop_index("uq_active_document", table_name="documents")
