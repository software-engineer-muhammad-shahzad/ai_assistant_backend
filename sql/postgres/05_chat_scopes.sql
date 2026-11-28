-- ============================================================================
-- 05_chat_scopes.sql  -  the file attached in a chat, and the scope of each question   (PostgreSQL 19)
--
-- Oracle equivalent: 08_chat_scopes.sql
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 04_chat_history.sql
-- Safe to run again: ADD COLUMN IF NOT EXISTS skips a column that exists (together with its CHECK constraint).
-- (The scope columns were replaced by SEARCH_IN in 07_chat_sources.sql but are kept, as in Oracle.)
-- ============================================================================

ALTER TABLE chat_sessions
  ADD COLUMN IF NOT EXISTS attached_file_name varchar(500);

ALTER TABLE chat_messages
  ADD COLUMN IF NOT EXISTS scope varchar(20)
      CONSTRAINT ck_chat_messages_scope CHECK (scope IN ('THIS_DOC', 'MY_UPLOADS', 'KNOWLEDGE', 'ALL')),
  ADD COLUMN IF NOT EXISTS scope_file_name varchar(500);
