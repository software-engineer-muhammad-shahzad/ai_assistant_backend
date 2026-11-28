-- ============================================================================
-- 10_chat_sources.sql  -  the "Search in" selection of a chat (which documents the chatbot may search)
--
-- Run as : safety_offline_db        Run in: SQL Developer, as a script (F5)
--
-- Adds a JSON column to CHAT_SESSIONS (the selection of the chat, restored when it is reopened) and to
-- CHAT_MESSAGES (the exact selection used for each question). It does not touch any data.
-- Run it ONCE, after 07, 08_chat_scopes and 08_chat_attachments (a second run stops with
-- "column already exists", which is harmless).
-- ============================================================================

PROMPT
PROMPT ##### 10_chat_sources.sql #####

PROMPT
PROMPT Step 1 of 2: CHAT_SESSIONS gets SEARCH_IN
ALTER TABLE chat_sessions ADD (search_in CLOB);
ALTER TABLE chat_sessions ADD CONSTRAINT ck_chat_sessions_search_in CHECK (search_in IS JSON);

PROMPT Step 2 of 2: CHAT_MESSAGES gets SEARCH_IN
ALTER TABLE chat_messages ADD (search_in CLOB);
ALTER TABLE chat_messages ADD CONSTRAINT ck_chat_messages_search_in CHECK (search_in IS JSON);

PROMPT
PROMPT 10 completed

SELECT table_name, column_name FROM user_tab_columns WHERE table_name IN ('CHAT_SESSIONS', 'CHAT_MESSAGES') AND column_name = 'SEARCH_IN' ORDER BY 1;
