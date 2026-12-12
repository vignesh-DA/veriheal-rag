from datetime import date
from uuid import uuid5

from sqlalchemy.dialects.postgresql import insert

from veriheal.db.models import KnowledgeGap


def gate(query_id, question, tenant, domain, vector, score, threshold, database):
    """Persist low-confidence gaps before any generation is attempted."""
    if score >= threshold:
        return False
    with database.begin() as db:
        db.execute(
            insert(KnowledgeGap)
            .values(
                gap_id=uuid5(tenant, query_id),
                tenant_id=tenant,
                query_text=question,
                query_embedding=vector,
                structured_features={"query_id": query_id},
                domain=domain,
                as_of_date=date.today(),
                top_rerank_score=score,
                status="OPEN",
            )
            .on_conflict_do_nothing()
        )
    return True
