-- ============================================================================
-- 04_chat_history.sql  -  CHAT_SESSIONS and CHAT_MESSAGES   (PostgreSQL 19)
--
-- Oracle equivalent: 07_chat_history.sql
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 01_departments_users.sql
-- Safe to run again: every statement uses IF NOT EXISTS, nothing is dropped.
-- The three source / follow-up columns are jsonb (Oracle: CLOB with IS JSON checks). Long texts are text (Oracle: CLOB).
-- Deleting a chat session deletes its messages (ON DELETE CASCADE), as in Oracle.
-- ============================================================================

CREATE TABLE IF NOT EXISTS chat_sessions (
  session_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  user_id    bigint        NOT NULL,
  title      varchar(200),
  created_at timestamptz   NOT NULL DEFAULT now(),
  updated_at timestamptz   NOT NULL DEFAULT now(),
  is_deleted boolean       NOT NULL DEFAULT false,
  CONSTRAINT fk_chat_sessions_user FOREIGN KEY (user_id) REFERENCES app_users (user_id)
);

CREATE TABLE IF NOT EXISTS chat_messages (
  message_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  session_id    bigint        NOT NULL,
  role          varchar(10)   NOT NULL,
  content       text,
  search_query  text,
  used_sources  jsonb,
  other_sources jsonb,
  followups     jsonb,
  answer_found  boolean,
  model         varchar(100),
  created_at    timestamptz   NOT NULL DEFAULT now(),
  CONSTRAINT ck_chat_messages_role    CHECK (role IN ('user', 'assistant')),
  CONSTRAINT fk_chat_messages_session FOREIGN KEY (session_id) REFERENCES chat_sessions (session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_user    ON chat_sessions (user_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages (session_id, created_at);
