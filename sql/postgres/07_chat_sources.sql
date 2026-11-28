-- ============================================================================
-- 07_chat_sources.sql  -  the "Search in" selection of a chat   (PostgreSQL 19)
--
-- Oracle equivalent: 10_chat_sources.sql
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 04_chat_history.sql
-- Safe to run again: ADD COLUMN IF NOT EXISTS skips a column that exists.
-- SEARCH_IN is jsonb (Oracle: CLOB with an IS JSON check): the selection of the chat, and the exact selection used
-- for each question.
-- ============================================================================

ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS search_in jsonb;
ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS search_in jsonb;
