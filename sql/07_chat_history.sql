-- ============================================================================
-- 07_chat_history.sql  -  saved chats (each user sees only their own)
--
-- Run as : safety_offline_db        Run in: SQL Developer, as a script (F5)
--
-- Creates CHAT_SESSIONS and CHAT_MESSAGES and their indexes. It does not touch
-- any other table. Run it ONCE (a second run stops with "name is already used",
-- which is harmless: saved chats are never dropped by this script).
-- All times are UTC (the application writes them in UTC).
-- ============================================================================

PROMPT
PROMPT ##### 07_chat_history.sql #####

PROMPT
PROMPT Step 1 of 3: create CHAT_SESSIONS (one row per chat)
CREATE TABLE chat_sessions (
  session_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  user_id    NUMBER        NOT NULL,
  title      VARCHAR2(200),
  created_at TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL,
  updated_at TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL,
  is_deleted NUMBER(1)     DEFAULT 0 NOT NULL,
  CONSTRAINT ck_chat_sessions_deleted CHECK (is_deleted IN (0, 1)),
  CONSTRAINT fk_chat_sessions_user    FOREIGN KEY (user_id) REFERENCES app_users (user_id)
);

PROMPT Step 2 of 3: create CHAT_MESSAGES (the questions and answers of a chat)
CREATE TABLE chat_messages (
  message_id    NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  session_id    NUMBER        NOT NULL,
  role          VARCHAR2(10)  NOT NULL,
  content       CLOB,
  search_query  CLOB,
  used_sources  CLOB,
  other_sources CLOB,
  followups     CLOB,
  answer_found  NUMBER(1),
  model         VARCHAR2(100),
  created_at    TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL,
  CONSTRAINT ck_chat_messages_role    CHECK (role IN ('user', 'assistant')),
  CONSTRAINT ck_chat_messages_used    CHECK (used_sources IS JSON),
  CONSTRAINT ck_chat_messages_other   CHECK (other_sources IS JSON),
  CONSTRAINT ck_chat_messages_follow  CHECK (followups IS JSON),
  CONSTRAINT ck_chat_messages_found   CHECK (answer_found IN (0, 1)),
  CONSTRAINT fk_chat_messages_session FOREIGN KEY (session_id) REFERENCES chat_sessions (session_id) ON DELETE CASCADE
);

PROMPT Step 3 of 3: create the indexes
CREATE INDEX idx_chat_sessions_user   ON chat_sessions (user_id, updated_at);
CREATE INDEX idx_chat_messages_session ON chat_messages (session_id, created_at);

PROMPT
PROMPT 07 completed

SELECT table_name FROM user_tables WHERE table_name IN ('CHAT_SESSIONS','CHAT_MESSAGES') ORDER BY 1;
