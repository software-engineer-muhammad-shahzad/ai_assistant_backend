-- Typo-tolerant keyword search (pg_trgm). Run as safety_app: pg_trgm is a "trusted" extension, so the owner of the
-- database may create it. Creates the extension and one index; no data is changed.
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE INDEX IF NOT EXISTS document_chunks_trgm_idx ON document_chunks USING gin (chunk_text gin_trgm_ops);
