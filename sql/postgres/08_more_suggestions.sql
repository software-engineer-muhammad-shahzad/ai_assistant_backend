-- ============================================================================
-- 08_more_suggestions.sql  -  "What else can I ask?" under an answer   (PostgreSQL 19)
--
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 04_chat_history.sql
-- Safe to run again: ADD COLUMN IF NOT EXISTS skips a column that exists.
-- MORE_ROUNDS counts how many times the user asked for more suggestions under this answer (the limit is
-- MORE_SUGGESTIONS_MAX_ROUNDS in backend/.env). The extra suggestions themselves are added to FOLLOWUPS.
-- ============================================================================

ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS more_rounds smallint NOT NULL DEFAULT 0;
