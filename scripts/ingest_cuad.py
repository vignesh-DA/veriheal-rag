"""Index full CUAD contract contexts, independent of gold answer boundaries."""

import hashlib
import json
import re
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import insert

from scripts.prepare_cuad import ROOT
from veriheal.config import Settings
from veriheal.db.models import Chunk, Document, Tenant

CUAD = uuid5(NAMESPACE_URL, "urn:veriheal:cuad")


def passages(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.stem:
        raise ValueError(f"Changed contract {path.stem}")
    context = raw.decode()
    words = list(re.finditer(r"\S+", context))
    for start in range(0, len(words), 160):
        a, b = words[start].start(), words[min(start + 199, len(words) - 1)].end()
        yield a, b, context[a:b]


def write_document(engine, path, encode, device):
    doc = uuid5(CUAD, path.stem)
    with engine.begin() as db:
        result = db.scalar(
            insert(Document)
            .values(
                doc_id=doc,
                tenant_id=CUAD,
                logical_doc_key=path.stem,
                version_num=1,
                title=path.stem,
                domain="legal",
                status="ACTIVE",
                file_path=str(path),
                sha256=path.stem,
            )
            .on_conflict_do_nothing()
            .returning(Document.doc_id)
        )
        if result is None:
            return False
        for i, (a, b, passage) in enumerate(passages(path)):
            db.execute(
                insert(Chunk).values(
                    chunk_id=uuid5(doc, str(i)),
                    tenant_id=CUAD,
                    doc_id=doc,
                    chunk_index=i,
                    section_path="",
                    page_numbers=[],
                    bboxes=[],
                    raw_text=passage,
                    contextualized_text=passage,
                    embedding=encode(i, passage),
                    structured_features={"start": a, "end": b, "embedding_device": device},
                    sha256=hashlib.sha256(passage.encode()).hexdigest(),
                )
            )
    return True


def ingest():
    from sentence_transformers import SentenceTransformer

    from scripts.ingest_corpus import ROOT as DATA

    engine = create_engine(Settings().database_url)
    with engine.begin() as db:
        db.execute(insert(Tenant).values(tenant_id=CUAD, name="CUAD").on_conflict_do_nothing())
        present = set(db.scalars(select(Document.sha256).where(Document.tenant_id == CUAD)))
    paths = sorted(p for p in (ROOT / "documents").glob("*.txt") if p.stem not in present)
    if paths:
        winner = json.loads((DATA / "embedding.json").read_text())["winner"]
        encoder = SentenceTransformer(winner["model"], revision=winner["revision"], device="cpu")
        encoder.max_seq_length = 512
        for path in paths:
            if write_document(
                engine, path, lambda i, s: encoder.encode(s, normalize_embeddings=True), "cpu"
            ):
                print("Indexed CUAD contract", path.stem, flush=True)


if __name__ == "__main__":
    ingest()
