-- ============================================================================
-- 08_chat_attachments.sql  -  where a document came from: My Uploads tab or a chat
--
-- Run as : safety_offline_db        Run in: SQL Developer, as a script (F5)
--
-- Adds two columns to DOCUMENTS. It does not touch any data: every existing document gets origin UPLOADS.
-- Run it ONCE, after 08_chat_scopes.sql (a second run stops with "column already exists", which is harmless).
-- ============================================================================

PROMPT
PROMPT ##### 08_chat_attachments.sql #####

PROMPT
PROMPT Step 1 of 3: DOCUMENTS gets ORIGIN (UPLOADS = My Uploads tab, CHAT = paperclip in a chat) and CHAT_SESSION_ID
ALTER TABLE documents ADD (origin VARCHAR2(10) DEFAULT 'UPLOADS' NOT NULL, chat_session_id NUMBER);

PROMPT Step 2 of 3: only the two known origins
ALTER TABLE documents ADD CONSTRAINT ck_documents_origin CHECK (origin IN ('UPLOADS', 'CHAT'));

PROMPT Step 3 of 3: index to find the files of a chat
CREATE INDEX idx_docs_chat_session ON documents (chat_session_id);

PROMPT
PROMPT 08 attachments completed

SELECT column_name, data_type FROM user_tab_columns WHERE table_name = 'DOCUMENTS' AND column_name IN ('ORIGIN', 'CHAT_SESSION_ID') ORDER BY 1;
