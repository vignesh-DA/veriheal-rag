from uuid import uuid4

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, mapped_column


class Base(DeclarativeBase):
    pass


class Tenant(Base):
    __tablename__ = "tenants"

    tenant_id = mapped_column(Uuid, primary_key=True, default=uuid4)
    name = mapped_column(Text, nullable=False)
    active_corpus_version = mapped_column(BigInteger, server_default="1", nullable=False)
    updated_at = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class Document(Base):
    __tablename__ = "documents"

    doc_id = mapped_column(Uuid, primary_key=True, default=uuid4)
    tenant_id = mapped_column(Uuid, ForeignKey("tenants.tenant_id"), nullable=False)
    logical_doc_key = mapped_column(Text, nullable=False)
    version_num = mapped_column(Integer, nullable=False)
    title = mapped_column(Text, nullable=False)
    domain = mapped_column(Text, nullable=False)
    effective_date = mapped_column(Date, nullable=True)
    supersedes_doc_id = mapped_column(Uuid, nullable=True)
    status = mapped_column(Text, nullable=False)
    file_path = mapped_column(Text, nullable=False)
    sha256 = mapped_column(Text, nullable=False)
    created_at = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        UniqueConstraint("tenant_id", "doc_id"),
        ForeignKeyConstraint(
            ["tenant_id", "supersedes_doc_id"], ["documents.tenant_id", "documents.doc_id"]
        ),
        CheckConstraint("status IN ('STAGING', 'ACTIVE', 'SUPERSEDED')"),
        Index(
            "uq_active_document",
            "tenant_id",
            "logical_doc_key",
            unique=True,
            postgresql_where=text("status='ACTIVE'"),
        ),
        Index("ix_documents_scope", "tenant_id", "status"),
        UniqueConstraint("tenant_id", "logical_doc_key", "version_num"),
    )


class Chunk(Base):
    __tablename__ = "chunks"

    chunk_id = mapped_column(Uuid, primary_key=True, default=uuid4)
    tenant_id = mapped_column(Uuid, ForeignKey("tenants.tenant_id"), nullable=False)
    doc_id = mapped_column(Uuid, nullable=False)
    chunk_index = mapped_column(Integer, nullable=False)
    section_path = mapped_column(Text, nullable=False)
    page_numbers = mapped_column(ARRAY(Integer), nullable=False)
    bboxes = mapped_column(JSONB, nullable=False)
    raw_text = mapped_column(Text, nullable=False)
    contextualized_text = mapped_column(Text, nullable=False)
    embedding = mapped_column(VECTOR(1024), nullable=False)
    tsv = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english'::regconfig, contextualized_text)", persisted=True),
        nullable=False,
    )
    structured_features = mapped_column(JSONB, nullable=False)
    sha256 = mapped_column(Text, nullable=False)
    created_at = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    invalid_at = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (
        UniqueConstraint("tenant_id", "chunk_id"),
        ForeignKeyConstraint(["tenant_id", "doc_id"], ["documents.tenant_id", "documents.doc_id"]),
        Index(
            "ix_chunks_ann",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        Index("ix_chunks_structured_features", "structured_features", postgresql_using="gin"),
        Index("ix_chunks_scope", "tenant_id", "invalid_at"),
        UniqueConstraint("tenant_id", "doc_id", "chunk_index"),
    )


class CachedResponse(Base):
    __tablename__ = "cached_responses"

    response_id = mapped_column(Uuid, primary_key=True, default=uuid4)
    tenant_id = mapped_column(Uuid, ForeignKey("tenants.tenant_id"), nullable=False)
    query_text = mapped_column(Text, nullable=False)
    query_embedding = mapped_column(VECTOR(1024), nullable=False)
    as_of_date = mapped_column(Date, nullable=False)
    corpus_version = mapped_column(BigInteger, nullable=False)
    answer_text = mapped_column(Text, nullable=False)
    status = mapped_column(Text, nullable=False)
    hit_count = mapped_column(BigInteger, server_default="1", nullable=False)
    last_hit_at = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    created_at = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    invalid_at = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (
        UniqueConstraint("tenant_id", "response_id"),
        Index(
            "ix_cached_responses_ann",
            "query_embedding",
            postgresql_using="hnsw",
            postgresql_ops={"query_embedding": "vector_cosine_ops"},
        ),
        CheckConstraint("status IN ('VALID', 'NEEDS_REPAIR', 'ABSTAINED', 'CONFLICT_FLAGGED')"),
        Index("ix_cached_responses_scope", "tenant_id", "status", "invalid_at"),
    )


class Claim(Base):
    __tablename__ = "claims"

    claim_id = mapped_column(Uuid, primary_key=True, default=uuid4)
    tenant_id = mapped_column(Uuid, ForeignKey("tenants.tenant_id"), nullable=False)
    response_id = mapped_column(Uuid, nullable=False)
    statement = mapped_column(Text, nullable=False)
    verbatim_quote = mapped_column(Text, nullable=False)
    claim_embedding = mapped_column(VECTOR(1024), nullable=False)
    tsv = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english'::regconfig, statement)", persisted=True),
        nullable=False,
    )
    structured_features = mapped_column(JSONB, nullable=False)
    calculation_json = mapped_column(JSONB, nullable=True)
    math_verified = mapped_column(Boolean, nullable=True)
    quote_exact_match = mapped_column(Boolean, nullable=False)
    nli_score = mapped_column(Float, nullable=True)
    status = mapped_column(Text, nullable=False)
    repaired_from_claim_id = mapped_column(Uuid, nullable=True)
    created_at = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    invalid_at = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (
        UniqueConstraint("tenant_id", "claim_id"),
        ForeignKeyConstraint(
            ["tenant_id", "response_id"],
            ["cached_responses.tenant_id", "cached_responses.response_id"],
        ),
        Index(
            "ix_claims_ann",
            "claim_embedding",
            postgresql_using="hnsw",
            postgresql_ops={"claim_embedding": "vector_cosine_ops"},
        ),
        Index("ix_claims_tsv", "tsv", postgresql_using="gin"),
        Index("ix_claims_structured_features", "structured_features", postgresql_using="gin"),
        CheckConstraint("status IN ('VALID', 'STALE', 'CONFLICT_FLAGGED', 'RETIRED')"),
        ForeignKeyConstraint(
            ["tenant_id", "repaired_from_claim_id"], ["claims.tenant_id", "claims.claim_id"]
        ),
        CheckConstraint(
            "nli_score IS NOT NULL OR (math_verified IS TRUE AND "
            "jsonb_typeof(calculation_json) IS NOT DISTINCT FROM 'object')",
            name="claim_score_or_math",
        ),
        Index("ix_claims_scope", "tenant_id", "status", "invalid_at"),
    )


class KnowledgeGap(Base):
    __tablename__ = "knowledge_gaps"

    gap_id = mapped_column(Uuid, primary_key=True, default=uuid4)
    tenant_id = mapped_column(Uuid, ForeignKey("tenants.tenant_id"), nullable=False)
    query_text = mapped_column(Text, nullable=False)
    query_embedding = mapped_column(VECTOR(1024), nullable=False)
    tsv = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english'::regconfig, query_text)", persisted=True),
        nullable=False,
    )
    structured_features = mapped_column(JSONB, nullable=False)
    domain = mapped_column(Text, nullable=False)
    as_of_date = mapped_column(Date, nullable=False)
    top_rerank_score = mapped_column(Float, nullable=False)
    status = mapped_column(Text, nullable=False)
    created_at = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    resolved_at = mapped_column(DateTime(timezone=True), nullable=True)
    recovered_response_id = mapped_column(Uuid, nullable=True)
    __table_args__ = (
        UniqueConstraint("tenant_id", "gap_id"),
        Index(
            "ix_knowledge_gaps_ann",
            "query_embedding",
            postgresql_using="hnsw",
            postgresql_ops={"query_embedding": "vector_cosine_ops"},
        ),
        Index("ix_knowledge_gaps_tsv", "tsv", postgresql_using="gin"),
        Index(
            "ix_knowledge_gaps_structured_features", "structured_features", postgresql_using="gin"
        ),
        CheckConstraint("status IN ('OPEN', 'RECOVERED')"),
        ForeignKeyConstraint(
            ["tenant_id", "recovered_response_id"],
            ["cached_responses.tenant_id", "cached_responses.response_id"],
        ),
        Index("ix_knowledge_gaps_scope", "tenant_id", "status"),
    )


class DependencyEdge(Base):
    __tablename__ = "dependency_edges"

    edge_id = mapped_column(Uuid, primary_key=True, default=uuid4)
    tenant_id = mapped_column(Uuid, ForeignKey("tenants.tenant_id"), nullable=False)
    source_type = mapped_column(Text, nullable=False)
    source_id = mapped_column(Uuid, nullable=False)
    target_type = mapped_column(Text, nullable=False)
    target_id = mapped_column(Uuid, nullable=False)
    edge_type = mapped_column(Text, nullable=False)
    confidence = mapped_column(Float, nullable=False)
    created_at = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    invalid_at = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (
        UniqueConstraint("tenant_id", "edge_id"),
        CheckConstraint("source_type IN ('DOCUMENT', 'CHUNK', 'CLAIM')"),
        CheckConstraint("target_type IN ('DOCUMENT', 'CHUNK', 'CLAIM', 'RESPONSE')"),
        CheckConstraint("edge_type IN ('SUPPORTS', 'SUPERSEDES', 'CONTRADICTS', 'DERIVED_FROM')"),
        Index(
            "uq_live_support",
            "tenant_id",
            "source_type",
            "source_id",
            "target_type",
            "target_id",
            "edge_type",
            unique=True,
            postgresql_where=text(
                "invalid_at IS NULL AND edge_type IN ('SUPPORTS','DERIVED_FROM')"
            ),
        ),
        Index("ix_dependency_edges_scope", "tenant_id", "invalid_at"),
        Index("ix_edges_source", "tenant_id", "source_type", "source_id"),
        Index("ix_edges_target", "tenant_id", "target_type", "target_id"),
    )
