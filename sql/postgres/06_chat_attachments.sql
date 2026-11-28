-- ============================================================================
-- 06_chat_attachments.sql  -  where a document came from: My Uploads tab or a chat   (PostgreSQL 19)
--
-- Oracle equivalent: 08_chat_attachments.sql
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 03_documents.sql
-- Safe to run again: ADD COLUMN IF NOT EXISTS skips a column that exists (together with its CHECK constraint).
-- Every existing document gets origin 'UPLOADS'.
-- ============================================================================

ALTER TABLE documents
  ADD COLUMN IF NOT EXISTS origin varchar(10) NOT NULL DEFAULT 'UPLOADS'
      CONSTRAINT ck_documents_origin CHECK (origin IN ('UPLOADS', 'CHAT')),
  ADD COLUMN IF NOT EXISTS chat_session_id bigint;

CREATE INDEX IF NOT EXISTS idx_docs_chat_session ON documents (chat_session_id);
