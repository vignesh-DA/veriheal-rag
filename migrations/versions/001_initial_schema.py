from pathlib import Path

from alembic import op

revision = "001"
down_revision = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector VERSION '1.0.0'")
    sql = (Path(__file__).resolve().parents[1] / "001_schema.sql").read_text(encoding="utf8")
    for statement in sql.split(";"):
        if statement.strip():
            op.execute(statement.strip())


def downgrade():
    for table in (
        "knowledge_gaps",
        "claims",
        "dependency_edges",
        "chunks",
        "cached_responses",
        "documents",
        "tenants",
    ):
        op.drop_table(table)
