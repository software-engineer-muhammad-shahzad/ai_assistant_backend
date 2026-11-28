-- ============================================================================
-- 03_documents.sql  -  DOCUMENTS and DOCUMENT_CHUNKS (vectors + keyword search)   (PostgreSQL 19 + pgvector 0.8.7)
--
-- Oracle equivalent: the live DOCUMENTS / DOCUMENT_CHUNKS tables (they have no script in backend/sql) and
-- 03_text_index.sql (the Oracle Text keyword index).
-- Run as : safety_app (NOT postgres)      Database: safety_ai
-- Needs  : the "vector" extension (already created by an administrator; check with  \dx  in psql).
-- Safe to run again: every statement uses IF NOT EXISTS, nothing is dropped.
--
-- Vectors   : embedding vector(1024) (bge-m3), cosine distance, HNSW index.
-- Keywords  : chunk_tsv is a generated tsvector with the 'simple' configuration (no stemming, no stop words, so it
--             works for English and Urdu), searched through a GIN index. This replaces Oracle Text
--             (CONTEXT index, WORLD_LEXER, SYNC ON COMMIT): a generated column is always in step with chunk_text,
--             so a new chunk is searchable as soon as its INSERT commits.
--             IMPORTANT: the database must use a Unicode-aware locale, otherwise Urdu letters are not treated
--             as letters. Check with:   SELECT to_tsvector('simple', 'safety قواعد rules');
--             (it must return three words: 'قواعد' 'rules' 'safety').
-- ============================================================================

CREATE TABLE IF NOT EXISTS documents (
  doc_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  file_name     varchar(500)  NOT NULL,
  file_path     varchar(1000) NOT NULL,
  file_type     varchar(20),
  file_hash     varchar(64)   NOT NULL,
  source_type   varchar(20)   NOT NULL DEFAULT 'KNOWLEDGE',
  owner_user    varchar(100),
  status        varchar(20)   NOT NULL DEFAULT 'PENDING',
  error_message varchar(4000),
  page_count    integer,
  chunk_count   integer,
  uploaded_at   timestamptz   NOT NULL DEFAULT now(),
  indexed_at    timestamptz,
  expires_at    timestamptz,
  CONSTRAINT ck_docs_source CHECK (source_type IN ('KNOWLEDGE', 'USER_UPLOAD')),
  CONSTRAINT ck_docs_status CHECK (status IN ('PENDING', 'PROCESSING', 'READY', 'FAILED', 'ARCHIVED'))
);

CREATE TABLE IF NOT EXISTS document_chunks (
  chunk_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  doc_id      bigint        NOT NULL,
  chunk_index integer       NOT NULL,
  page_number integer,
  chunk_text  text          NOT NULL,
  embedding   vector(1024)  NOT NULL,
  created_at  timestamptz   DEFAULT now(),
  chunk_tsv   tsvector GENERATED ALWAYS AS (to_tsvector('simple', chunk_text)) STORED,
  CONSTRAINT fk_chunks_doc FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);

-- documents (same names as Oracle) ...
CREATE INDEX IF NOT EXISTS idx_docs_hash   ON documents (file_hash);
CREATE INDEX IF NOT EXISTS idx_docs_source ON documents (source_type, owner_user);
-- ... and indexes for the other WHERE clauses of the storage code (new in PostgreSQL)
CREATE INDEX IF NOT EXISTS idx_docs_path       ON documents (file_path);                  -- same file again, file in use
CREATE INDEX IF NOT EXISTS idx_docs_owner_name ON documents (owner_user, file_name);      -- an upload by its file name
CREATE INDEX IF NOT EXISTS idx_docs_expires    ON documents (expires_at) WHERE expires_at IS NOT NULL;   -- the daily clean-up

-- chunks: all chunks of a document in reading order (also the "next chunk" lookup)
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON document_chunks (doc_id, chunk_index);

-- vector search: cosine distance (ORDER BY embedding <=> $1)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
  ON document_chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

-- keyword search: WHERE chunk_tsv @@ to_tsquery('simple', ...)  ORDER BY ts_rank_cd(chunk_tsv, ...)
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON document_chunks USING gin (chunk_tsv);
