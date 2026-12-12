"""Domain-scoped reverse retrieval over claims and open questions."""

import json

from sqlalchemy import text

from veriheal.ingestion.features import extract_features


def _sql(collection):
    if collection == "OPEN":
        table, key, body, vector = "knowledge_gaps", "gap_id", "query_text", "query_embedding"
        scope = "x.domain=:domain"
    elif collection in ("VALID", "STALE"):
        table, key, body, vector = "claims", "claim_id", "statement", "claim_embedding"
        scope = """EXISTS (SELECT FROM dependency_edges e JOIN chunks c
            ON c.tenant_id=e.tenant_id AND c.chunk_id=e.source_id
            JOIN documents d ON d.tenant_id=c.tenant_id AND d.doc_id=c.doc_id
            WHERE e.target_id=x.claim_id AND e.target_type='CLAIM' AND e.source_type='CHUNK'
            AND e.edge_type='SUPPORTS' AND e.tenant_id=x.tenant_id AND d.domain=:domain)"""
        if collection == "VALID":
            scope += " AND x.invalid_at IS NULL"
    else:
        raise ValueError(collection)
    return text(f"""
    WITH pool AS NOT MATERIALIZED (
      SELECT x.* FROM {table} x WHERE x.tenant_id=:tenant AND x.status=:status AND {scope}
    ), terms AS (
      SELECT to_tsquery('simple',string_agg(quote_literal(term),' | ')) q
      FROM unnest(tsvector_to_array(to_tsvector('english',:body))) term
    ), dense AS (
      SELECT {key} id FROM pool ORDER BY {vector} <=> CAST(:vector AS vector) LIMIT :depth
    ), lex AS (
      SELECT {key} id FROM pool,terms WHERE tsv @@ q ORDER BY ts_rank_cd(tsv,q) DESC,{key} LIMIT :depth
    ), features AS (
      SELECT {key} id, (SELECT count(DISTINCT f.key) FROM jsonb_each(CAST(:features AS jsonb)) f
        CROSS JOIN LATERAL jsonb_array_elements_text(f.value) v
        WHERE (structured_features->f.key) ? v.value) overlap FROM pool
    ), struct AS (SELECT id FROM features WHERE overlap>0 ORDER BY overlap DESC,id LIMIT :depth),
    ranks AS (
      SELECT id,row_number() OVER (ORDER BY p.{vector} <=> CAST(:vector AS vector),id) pos
        FROM dense JOIN pool p ON p.{key}=id
      UNION ALL SELECT id,row_number() OVER (ORDER BY ts_rank_cd(p.tsv,terms.q) DESC,id)
        FROM lex JOIN pool p ON p.{key}=id CROSS JOIN terms
      UNION ALL SELECT id,row_number() OVER (ORDER BY overlap DESC,id)
        FROM struct JOIN features USING(id)
    )
    SELECT id,p.{body} body,sum(1.0/(60+pos)) score FROM ranks JOIN pool p ON p.{key}=id
    GROUP BY id,p.{body} ORDER BY score DESC,id LIMIT :k
    """)


async def reverse(db, tenant, domain, chunk, k=20):
    if k < 1:
        raise ValueError("Positive K required")
    candidates = []
    for collection in ("VALID", "OPEN", "STALE"):
        rows = await db.execute(
            _sql(collection),
            {
                "status": collection,
                "tenant": tenant,
                "domain": domain,
                "body": chunk.raw_text,
                "vector": json.dumps(list(map(float, chunk.embedding))),
                "features": json.dumps(extract_features(chunk.raw_text)),
                "depth": 2 * k,
                "k": k,
            },
        )
        candidates.extend(dict(collection=collection, **r) for r in rows.mappings())
    return sorted(candidates, key=lambda r: (-r["score"], str(r["id"])))[:k]
