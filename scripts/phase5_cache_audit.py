"""Structural v1 audit. Sensitive response and claim fields never leave PostgreSQL."""

import json

from sqlalchemy import text

from scripts.index_rbi import AS_OF, TENANT

AUDIT = text("""
with wanted as (
    select * from jsonb_to_recordset(cast(:queries as jsonb)) as q(query_id text, question text)
), response as (
    select q.query_id, 'response' as kind, r.response_id as id,
      btrim(r.answer_text) <> '' and r.hit_count >= 0 and r.last_hit_at is not null
      and vector_dims(r.query_embedding)=1024 and vector_norm(r.query_embedding)>0
      and exists (select from claims c where c.tenant_id=:tenant and c.response_id=r.response_id
                  and c.status='VALID' and c.invalid_at is null)
      and not exists (
        select from claims c where c.tenant_id=:tenant and c.response_id=r.response_id
        and c.status='VALID' and c.invalid_at is null and (
          btrim(c.statement)<>'' and btrim(c.verbatim_quote)<>'' and vector_norm(c.claim_embedding)>0
          and vector_dims(c.claim_embedding)=1024 and jsonb_typeof(c.structured_features)='object'
          and (c.calculation_json is null or jsonb_typeof(c.calculation_json) in ('null','object'))
          and (c.nli_score between 0 and 1 or (c.nli_score is null and c.math_verified is true
               and jsonb_typeof(c.calculation_json)='object')) is true
          and (select count(*) from dependency_edges e where e.tenant_id=:tenant and e.invalid_at is null
               and (e.source_type,e.target_type,e.edge_type)=('CHUNK','CLAIM','SUPPORTS')
               and e.target_id=c.claim_id)=1
          and exists (select from dependency_edges e join chunks k on k.chunk_id=e.source_id
                      and k.tenant_id=e.tenant_id where e.tenant_id=:tenant and e.invalid_at is null
                      and (e.source_type,e.target_type,e.edge_type)=('CHUNK','CLAIM','SUPPORTS')
                      and e.target_id=c.claim_id and k.doc_id=:doc and k.invalid_at is null)
          and exists (select from dependency_edges e where e.tenant_id=:tenant and e.invalid_at is null
                      and (e.source_type,e.target_type,e.edge_type)=('CLAIM','RESPONSE','DERIVED_FROM')
                      and e.source_id=c.claim_id and e.target_id=r.response_id)
        ) is not true
      ) as valid
    from wanted q join cached_responses r on r.query_text=q.question
    where r.tenant_id=:tenant and r.as_of_date=:day and r.corpus_version=1 and r.status='VALID' and r.invalid_at is null
), gap as (
    select q.query_id,'gap' as kind,g.gap_id as id,vector_norm(g.query_embedding)>0
        and vector_dims(g.query_embedding)=1024 and jsonb_typeof(g.structured_features)='object'
        and g.top_rerank_score > '-Infinity'::float and g.top_rerank_score < 'Infinity'::float as valid
    from wanted q join knowledge_gaps g on g.query_text=q.question
    where g.tenant_id=:tenant and g.status='OPEN' and g.resolved_at is null and g.as_of_date=:day
)
select * from response union all select * from gap
""")


def audit_ids(db, workload, doc, index):
    from uuid import uuid5

    records = db.execute(
        AUDIT,
        {
            "queries": json.dumps(
                [
                    {"query_id": q["query_id"], "question": q["question"]}
                    for q in workload["queries"]
                ]
            ),
            "tenant": TENANT,
            "doc": doc,
            "day": AS_OF,
        },
    )
    covered = set()
    for key, kind, identifier, valid in records:
        if index is not None and key not in index:
            continue
        if key in covered or not valid:
            raise ValueError(f"Duplicate or incomplete starting record: {key}")
        if index is not None:
            expected = index[key]
            if (kind == "gap" and (expected is not None or identifier != uuid5(TENANT, key))) or (
                kind == "response" and str(identifier) != expected
            ):
                raise ValueError(f"Frozen seed ID mismatch: {key}")
        covered.add(key)
    return [q for q in workload["query_ids"] if q not in covered]
