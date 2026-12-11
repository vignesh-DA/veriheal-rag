CREATE TABLE tenants (
	tenant_id UUID NOT NULL,
	name TEXT NOT NULL,
	active_corpus_version BIGINT DEFAULT '1' NOT NULL,
	updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
	PRIMARY KEY (tenant_id)
);

CREATE TABLE documents (
	doc_id UUID NOT NULL,
	tenant_id UUID NOT NULL,
	logical_doc_key TEXT NOT NULL,
	version_num INTEGER NOT NULL,
	title TEXT NOT NULL,
	domain TEXT NOT NULL,
	effective_date DATE,
	supersedes_doc_id UUID,
	status TEXT NOT NULL,
	file_path TEXT NOT NULL,
	sha256 TEXT NOT NULL,
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
	PRIMARY KEY (doc_id),
	UNIQUE (tenant_id, doc_id),
	FOREIGN KEY(tenant_id, supersedes_doc_id) REFERENCES documents (tenant_id, doc_id),
	CHECK (status IN ('STAGING', 'ACTIVE', 'SUPERSEDED')),
	UNIQUE (tenant_id, logical_doc_key, version_num),
	FOREIGN KEY(tenant_id) REFERENCES tenants (tenant_id)
);

CREATE INDEX ix_documents_scope ON documents (tenant_id, status);

CREATE TABLE cached_responses (
	response_id UUID NOT NULL,
	tenant_id UUID NOT NULL,
	query_text TEXT NOT NULL,
	query_embedding VECTOR(1024) NOT NULL,
	as_of_date DATE NOT NULL,
	corpus_version BIGINT NOT NULL,
	answer_text TEXT NOT NULL,
	status TEXT NOT NULL,
	hit_count BIGINT DEFAULT '1' NOT NULL,
	last_hit_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
	invalid_at TIMESTAMP WITH TIME ZONE,
	PRIMARY KEY (response_id),
	UNIQUE (tenant_id, response_id),
	CHECK (status IN ('VALID', 'NEEDS_REPAIR', 'ABSTAINED', 'CONFLICT_FLAGGED')),
	FOREIGN KEY(tenant_id) REFERENCES tenants (tenant_id)
);

CREATE INDEX ix_cached_responses_ann ON cached_responses USING hnsw (query_embedding vector_cosine_ops);

CREATE INDEX ix_cached_responses_scope ON cached_responses (tenant_id, status, invalid_at);

CREATE TABLE dependency_edges (
	edge_id UUID NOT NULL,
	tenant_id UUID NOT NULL,
	source_type TEXT NOT NULL,
	source_id UUID NOT NULL,
	target_type TEXT NOT NULL,
	target_id UUID NOT NULL,
	edge_type TEXT NOT NULL,
	confidence FLOAT NOT NULL,
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
	invalid_at TIMESTAMP WITH TIME ZONE,
	PRIMARY KEY (edge_id),
	UNIQUE (tenant_id, edge_id),
	CHECK (source_type IN ('DOCUMENT', 'CHUNK', 'CLAIM')),
	CHECK (target_type IN ('DOCUMENT', 'CHUNK', 'CLAIM', 'RESPONSE')),
	CHECK (edge_type IN ('SUPPORTS', 'SUPERSEDES', 'CONTRADICTS', 'DERIVED_FROM')),
	FOREIGN KEY(tenant_id) REFERENCES tenants (tenant_id)
);

CREATE INDEX ix_edges_target ON dependency_edges (tenant_id, target_type, target_id);

CREATE INDEX ix_dependency_edges_scope ON dependency_edges (tenant_id, invalid_at);

CREATE INDEX ix_edges_source ON dependency_edges (tenant_id, source_type, source_id);

CREATE TABLE chunks (
	chunk_id UUID NOT NULL,
	tenant_id UUID NOT NULL,
	doc_id UUID NOT NULL,
	chunk_index INTEGER NOT NULL,
	section_path TEXT NOT NULL,
	page_numbers INTEGER[] NOT NULL,
	bboxes JSONB NOT NULL,
	raw_text TEXT NOT NULL,
	contextualized_text TEXT NOT NULL,
	embedding VECTOR(1024) NOT NULL,
	tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english'::regconfig, contextualized_text)) STORED NOT NULL,
	structured_features JSONB NOT NULL,
	sha256 TEXT NOT NULL,
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
	invalid_at TIMESTAMP WITH TIME ZONE,
	PRIMARY KEY (chunk_id),
	UNIQUE (tenant_id, chunk_id),
	FOREIGN KEY(tenant_id, doc_id) REFERENCES documents (tenant_id, doc_id),
	UNIQUE (tenant_id, doc_id, chunk_index),
	FOREIGN KEY(tenant_id) REFERENCES tenants (tenant_id)
);

CREATE INDEX ix_chunks_tsv ON chunks USING gin (tsv);

CREATE INDEX ix_chunks_ann ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX ix_chunks_structured_features ON chunks USING gin (structured_features);

CREATE INDEX ix_chunks_scope ON chunks (tenant_id, invalid_at);

CREATE TABLE claims (
	claim_id UUID NOT NULL,
	tenant_id UUID NOT NULL,
	response_id UUID NOT NULL,
	statement TEXT NOT NULL,
	verbatim_quote TEXT NOT NULL,
	claim_embedding VECTOR(1024) NOT NULL,
	tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english'::regconfig, statement)) STORED NOT NULL,
	structured_features JSONB NOT NULL,
	calculation_json JSONB,
	math_verified BOOLEAN,
	quote_exact_match BOOLEAN NOT NULL,
	nli_score FLOAT NOT NULL,
	status TEXT NOT NULL,
	repaired_from_claim_id UUID,
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
	invalid_at TIMESTAMP WITH TIME ZONE,
	PRIMARY KEY (claim_id),
	UNIQUE (tenant_id, claim_id),
	FOREIGN KEY(tenant_id, response_id) REFERENCES cached_responses (tenant_id, response_id),
	CHECK (status IN ('VALID', 'STALE', 'CONFLICT_FLAGGED', 'RETIRED')),
	FOREIGN KEY(tenant_id, repaired_from_claim_id) REFERENCES claims (tenant_id, claim_id),
	FOREIGN KEY(tenant_id) REFERENCES tenants (tenant_id)
);

CREATE INDEX ix_claims_scope ON claims (tenant_id, status, invalid_at);

CREATE INDEX ix_claims_ann ON claims USING hnsw (claim_embedding vector_cosine_ops);

CREATE INDEX ix_claims_tsv ON claims USING gin (tsv);

CREATE INDEX ix_claims_structured_features ON claims USING gin (structured_features);

CREATE TABLE knowledge_gaps (
	gap_id UUID NOT NULL,
	tenant_id UUID NOT NULL,
	query_text TEXT NOT NULL,
	query_embedding VECTOR(1024) NOT NULL,
	tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english'::regconfig, query_text)) STORED NOT NULL,
	structured_features JSONB NOT NULL,
	domain TEXT NOT NULL,
	as_of_date DATE NOT NULL,
	top_rerank_score FLOAT NOT NULL,
	status TEXT NOT NULL,
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
	resolved_at TIMESTAMP WITH TIME ZONE,
	recovered_response_id UUID,
	PRIMARY KEY (gap_id),
	UNIQUE (tenant_id, gap_id),
	CHECK (status IN ('OPEN', 'RECOVERED')),
	FOREIGN KEY(tenant_id, recovered_response_id) REFERENCES cached_responses (tenant_id, response_id),
	FOREIGN KEY(tenant_id) REFERENCES tenants (tenant_id)
);

CREATE INDEX ix_knowledge_gaps_scope ON knowledge_gaps (tenant_id, status);

CREATE INDEX ix_knowledge_gaps_structured_features ON knowledge_gaps USING gin (structured_features);

CREATE INDEX ix_knowledge_gaps_tsv ON knowledge_gaps USING gin (tsv);

CREATE INDEX ix_knowledge_gaps_ann ON knowledge_gaps USING hnsw (query_embedding vector_cosine_ops);
