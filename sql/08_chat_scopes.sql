-- ============================================================================
-- 08_chat_scopes.sql  -  the document attached in a chat, and the search scope of each question
--
-- Run as : safety_offline_db        Run in: SQL Developer, as a script (F5)
--
-- Run 07_chat_history.sql first. This adds columns to CHAT_SESSIONS and CHAT_MESSAGES; it does not touch
-- any data. Run it ONCE (a second run stops with "column already exists", which is harmless).
-- ============================================================================

PROMPT
PROMPT ##### 08_chat_scopes.sql #####

PROMPT
PROMPT Step 1 of 2: CHAT_SESSIONS gets the file attached in the chat
ALTER TABLE chat_sessions ADD (attached_file_name VARCHAR2(500));

PROMPT Step 2 of 2: CHAT_MESSAGES gets the search scope of the question
ALTER TABLE chat_messages ADD (scope VARCHAR2(20), scope_file_name VARCHAR2(500));
ALTER TABLE chat_messages ADD CONSTRAINT ck_chat_messages_scope CHECK (scope IN ('THIS_DOC', 'MY_UPLOADS', 'KNOWLEDGE', 'ALL'));

PROMPT
PROMPT 08 completed

SELECT column_name FROM user_tab_columns WHERE table_name IN ('CHAT_SESSIONS', 'CHAT_MESSAGES') AND column_name IN ('ATTACHED_FILE_NAME', 'SCOPE', 'SCOPE_FILE_NAME') ORDER BY 1;
