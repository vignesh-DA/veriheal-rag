"""Validate a v1 starting-cache export before entering the database transaction."""

import math
from datetime import date, datetime
from uuid import uuid5


def fields(row, names):
    if not isinstance(row, dict) or set(row) != set(names.split()):
        raise ValueError(f"Expected fields: {names}")


def vector(values):
    if not isinstance(values, list) or len(values) != 1024 or not all(
        type(v) in (int, float) and math.isfinite(v) for v in values
    ) or not any(values):
        raise ValueError("Expected a finite, nonzero 1024-dimensional vector")
    return values


def attach_cache(payload, workload, snapshot):
    """Bind cache evidence to workload questions and v1 chunk indexes, without generation."""
    fields(snapshot, "schema document_sha256 responses claims gaps")
    doc = payload["document"]
    if snapshot["schema"] != "veriheal-starting-cache-v1" or snapshot["document_sha256"] != doc["sha256"]:
        raise ValueError("Starting cache version/document mismatch")
    for name in ("responses", "claims", "gaps"):
        if not isinstance(snapshot[name], list):
            raise TypeError(f"Expected list for {name}")
    questions = {q["query_id"]: q["question"] for q in workload["queries"]}
    if set(questions) != set(workload["query_ids"]) or len(set(questions.values())) != len(questions):
        raise ValueError("Workload questions must be uniquely addressable")
    tenant = doc["tenant_id"]
    chunks = {c["chunk_index"]: c for c in payload["chunks"]}
    responses, claims, gaps, edges = [], [], [], []
    ids = {}
    seen = set()
    for group in ("responses", "gaps"):
        for row in snapshot[group]:
            common = "query_id query_embedding as_of_date"
            fields(row, common + (" answer_text hit_count last_hit_at" if group == "responses"
                                   else " structured_features top_rerank_score"))
            q = row["query_id"]
            if q not in questions or q in seen:
                raise ValueError("Unexpected or duplicate starting query")
            seen.add(q)
            base = {"tenant_id": tenant, "as_of_date": date.fromisoformat(row["as_of_date"]),
                    "query_text": questions[q], "query_embedding": vector(row["query_embedding"])}
            key = uuid5(doc["doc_id"], f"{group}:{q}")
            if group == "responses":
                stamp = datetime.fromisoformat(row["last_hit_at"])
                if (not isinstance(row["answer_text"], str) or not row["answer_text"].strip()
                        or type(row["hit_count"]) is not int or row["hit_count"] < 0 or stamp.tzinfo is None):
                    raise ValueError("Invalid cached response")
                ids[q] = key
                responses.append({**base, "response_id": key, "answer_text": row["answer_text"],
                                  "corpus_version": 1, "hit_count": row["hit_count"], "last_hit_at": stamp,
                                  "status": "VALID", "invalid_at": None})
            else:
                if not isinstance(row["structured_features"], dict) or not math.isfinite(row["top_rerank_score"]):
                    raise ValueError("Invalid open gap")
                gaps.append({**base, "gap_id": key, "structured_features": row["structured_features"],
                             "top_rerank_score": row["top_rerank_score"], "domain": doc["domain"],
                             "status": "OPEN", "resolved_at": None, "recovered_response_id": None})
    if seen != set(questions):
        raise ValueError("Every workload query needs a cached response or gap")
    indexed = set()
    for row in snapshot["claims"]:
        fields(row, "query_id claim_index chunk_index statement verbatim_quote claim_embedding structured_features "
                    "calculation_json math_verified quote_exact_match nli_score")
        q, index = row["query_id"], row["claim_index"]
        if (q not in ids or type(index) is not int or index < 0 or (q, index) in indexed
                or type(row["chunk_index"]) is not int or row["chunk_index"] not in chunks):
            raise ValueError("Invalid claim provenance")
        indexed.add((q, index))
        score, calc = row["nli_score"], row["calculation_json"]
        if (any(not isinstance(row[k], str) or not row[k].strip() for k in ("statement", "verbatim_quote"))
                or not isinstance(row["structured_features"], dict) or type(row["quote_exact_match"]) is not bool
                or (calc is not None and not isinstance(calc, dict))
                or (row["math_verified"] is not None and type(row["math_verified"]) is not bool)
                or (score is not None and (type(score) not in (int, float) or not 0 <= score <= 1))
                or (score is None and not (row["math_verified"] is True and isinstance(calc, dict)))):
            raise ValueError("Invalid frozen claim evidence")
        aid = uuid5(ids[q], str(index))
        claim = {k: v for k, v in row.items() if k not in ("query_id", "claim_index", "chunk_index")}
        claim["claim_embedding"] = vector(claim["claim_embedding"])
        claims.append({**claim, "tenant_id": tenant, "claim_id": aid, "response_id": ids[q],
                       "status": "VALID", "invalid_at": None})
        cid = chunks[row["chunk_index"]]["chunk_id"]
        for src, sid, dst, did, kind in (("CHUNK", cid, "CLAIM", aid, "SUPPORTS"),
                                         ("CLAIM", aid, "RESPONSE", ids[q], "DERIVED_FROM")):
            edges.append({"edge_id": uuid5(tenant, f"{kind}:{sid}:{did}"), "tenant_id": tenant,
                          "source_type": src, "source_id": sid, "target_type": dst, "target_id": did,
                          "edge_type": kind, "confidence": 1.0, "invalid_at": None})
    if set(ids) != {q for q, _ in indexed}:
        raise ValueError("Cached response without claim")
    return {**payload, "responses": responses, "claims": claims, "gaps": gaps, "edges": payload["edges"] + edges}
