"""One-to-one alignment followed by tenant-scoped forward traversal."""

from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
from rapidfuzz.fuzz import ratio
from sqlalchemy import text


@dataclass(frozen=True)
class Change:
    kind: str
    before: object | None
    after: object | None


def align(old, new):
    """Reserve exact matches before fuzzy ones. Ties prefer nearby positions."""
    choices = []
    for i, a in enumerate(old):
        for j, b in enumerate(new):
            exact = a.sha256 == b.sha256 and a.raw_text == b.raw_text
            same = bool(a.section_path) and a.section_path == b.section_path
            path = (
                ratio(a.section_path, b.section_path) / 100
                if a.section_path and b.section_path
                else 0
            )
            lex = ratio(a.raw_text, b.raw_text) / 100
            cos = float(
                np.dot(a.embedding, b.embedding)
                / (np.linalg.norm(a.embedding) * np.linalg.norm(b.embedding))
            )
            if not (same or exact or lex >= 0.45 or cos >= 0.75):
                continue
            seq = SequenceMatcher(
                None, a.raw_text.split(), b.raw_text.split(), autojunk=False
            ).ratio()
            score = (path + lex + seq + cos) / 4
            if same or exact or score >= 0.55:
                choices.append((exact and same, exact, same, score, -abs(i - j), i, j))
    seen = set()
    matched = {}
    for _, exact, same, _, _, i, j in sorted(choices, reverse=True):
        if i not in matched and j not in seen:
            # Heading changes may alter the meaning of identical body text.
            unchanged = exact and old[i].section_path == new[j].section_path
            matched[i] = Change("UNCHANGED" if unchanged else "MODIFIED", old[i], new[j])
            seen.add(j)
    return [matched.get(i, Change("DELETED", a, None)) for i, a in enumerate(old)] + [
        Change("INSERTED", None, b) for j, b in enumerate(new) if j not in seen
    ]


async def explicit(db, tenant, changes):
    seeds = [x.before.chunk_id for x in changes if x.kind in ("MODIFIED", "DELETED")]
    if not seeds:
        return []
    return (
        await db.execute(
            text("""
        WITH RECURSIVE walk(root,kind,node,claim_id) AS (
          SELECT id,'CHUNK'::text,id,NULL::uuid FROM unnest(CAST(:seeds AS uuid[])) id
          UNION
          SELECT w.root,e.target_type,e.target_id,
            CASE WHEN e.target_type='CLAIM' THEN e.target_id ELSE w.claim_id END
          FROM walk w JOIN dependency_edges e ON e.tenant_id=:tenant
           AND e.source_type=w.kind AND e.source_id=w.node AND e.invalid_at IS NULL
          WHERE (e.source_type,e.target_type,e.edge_type) IN
            (('CHUNK','CLAIM','SUPPORTS'),('CLAIM','RESPONSE','DERIVED_FROM'))
        )
        SELECT w.root,c.claim_id,c.response_id FROM walk w
        JOIN claims c ON c.tenant_id=:tenant AND c.claim_id=w.claim_id AND c.response_id=w.node
        WHERE w.kind='RESPONSE' AND c.status='VALID' AND c.invalid_at IS NULL
        ORDER BY w.root,c.claim_id
    """),
            {"tenant": tenant, "seeds": seeds},
        )
    ).all()
