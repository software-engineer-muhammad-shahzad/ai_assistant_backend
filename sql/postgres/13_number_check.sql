-- ============================================================================
-- 13_number_check.sql  -  what the number check found wrong in an answer   (PostgreSQL 19)
--
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 04_chat_history.sql
-- Safe to run again: ADD COLUMN IF NOT EXISTS skips a column that exists.
-- NUMBER_CHECK is filled only when an answer had a number the sources do not say (features/chat/number_guard.py):
-- the unsupported values, the sentences, the first answer and what was done. It is never sent to the browser.
-- Until this file is run the application works as before; the record is only written to the terminal.
-- ============================================================================

ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS number_check jsonb;
