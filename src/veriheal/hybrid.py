"""Document-scoped hybrid search with reciprocal rank fusion and raw reranker logits."""

import numpy as np
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from sqlalchemy import text

SEARCH = text("""
WITH terms AS (
 SELECT to_tsquery('simple',coalesce(string_agg(quote_literal(term),' | '),'')) AS query
 FROM unnest(tsvector_to_array(to_tsvector('english',:query))) AS lexemes(term)
), dense AS (
 SELECT c.chunk_id,c.embedding <=> CAST(:vector AS vector) AS distance
 FROM chunks c JOIN documents d USING (doc_id,tenant_id)
 WHERE c.tenant_id=:tenant AND d.status='ACTIVE' AND c.invalid_at IS NULL
 AND (:scope='' OR d.logical_doc_key=:scope)
 ORDER BY c.embedding <=> CAST(:vector AS vector) LIMIT 40
), lexical AS (
 SELECT c.chunk_id,ts_rank_cd(c.tsv,terms.query) AS score
 FROM chunks c JOIN documents d USING (doc_id,tenant_id) CROSS JOIN terms
 WHERE c.tenant_id=:tenant AND d.status='ACTIVE' AND c.invalid_at IS NULL
 AND (:scope='' OR d.logical_doc_key=:scope) AND c.tsv @@ terms.query
 ORDER BY score DESC,c.chunk_id LIMIT 40
), ranks AS (
 SELECT chunk_id,row_number() OVER (ORDER BY distance,chunk_id) AS pos FROM dense
 UNION ALL SELECT chunk_id,row_number() OVER (ORDER BY score DESC,chunk_id) FROM lexical
), fused AS (
 SELECT chunk_id,sum(1.0/(60+pos)) AS rrf FROM ranks GROUP BY chunk_id
 ORDER BY rrf DESC,chunk_id LIMIT 20
)
SELECT c.chunk_id,c.raw_text,c.contextualized_text,d.logical_doc_key,c.page_numbers,f.rrf
FROM fused f JOIN chunks c USING(chunk_id) JOIN documents d USING(doc_id,tenant_id)
ORDER BY f.rrf DESC,c.chunk_id
""")


class HybridRetriever(BaseRetriever):
    database: object
    encoder: object | None = None
    query_vector: list[float] | None = None
    reranker: object
    tenant: str
    scope: str = ""

    def _get_relevant_documents(self, query, *, run_manager):
        from torch.nn import Identity

        vector = self.query_vector
        if vector is None:
            vector = self.encoder.encode([query], prompt_name="query", normalize_embeddings=True)[
                0
            ].tolist()
        with self.database.connect() as db:
            rows = db.execute(
                SEARCH,
                {
                    "query": query,
                    "vector": str(vector),
                    "tenant": self.tenant,
                    "scope": self.scope,
                },
            ).all()
        if not rows:
            return []
        scores = self.reranker.predict(
            [(query, r.contextualized_text) for r in rows],
            apply_softmax=False,
            activation_fn=Identity(),
            batch_size=2,
        )
        docs = [
            Document(
                page_content=r.raw_text,
                metadata={
                    "id": str(r.chunk_id),
                    "doc": r.logical_doc_key,
                    "pages": r.page_numbers,
                    "rerank_score": float(s),
                    "rrf": float(r.rrf),
                },
            )
            for r, s in zip(rows, np.asarray(scores).reshape(-1), strict=True)
        ]
        return sorted(docs, key=lambda d: -d.metadata["rerank_score"])[:5]
