-- ============================================================================
-- 14_feedback.sql  -  thumbs up / down on answers and their review   (PostgreSQL 19)
--
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 04_chat_history.sql
-- Safe to run again: every statement uses IF NOT EXISTS, nothing is dropped.
--
-- A row is a SNAPSHOT (question, answer, search question, sources, model, language, number check) and has NO foreign
-- key to the chat, the message or the user: it stays readable after the chat is archived or deleted. Rows older than
-- FEEDBACK_KEEP_MONTHS are removed by the daily background job.
-- Until this file is run the application works as before; only giving and reviewing feedback is not available.
-- ============================================================================

CREATE TABLE IF NOT EXISTS answer_feedback (
  feedback_id     bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  message_id      bigint        NOT NULL,
  session_id      bigint        NOT NULL,
  user_id         bigint        NOT NULL,
  employee_no     varchar(100),
  full_name       varchar(250),
  department_id   bigint,
  department      varchar(200),
  rating          varchar(4)    NOT NULL,
  reasons         jsonb         NOT NULL DEFAULT '[]'::jsonb,
  comment         varchar(500),
  question        text,
  answer          text,
  search_query    text,
  sources         jsonb         NOT NULL DEFAULT '[]'::jsonb,
  model           varchar(100),
  answer_language varchar(10),
  answer_found    boolean,
  number_check    jsonb,
  status          varchar(10)   NOT NULL DEFAULT 'open',
  admin_note      varchar(2000),
  reviewed_by     varchar(100),
  reviewed_at     timestamptz,
  exported_at     timestamptz,
  created_at      timestamptz   NOT NULL DEFAULT now(),
  updated_at      timestamptz   NOT NULL DEFAULT now(),
  CONSTRAINT ck_answer_feedback_rating CHECK (rating IN ('up', 'down')),
  CONSTRAINT ck_answer_feedback_status CHECK (status IN ('open', 'reviewed', 'fixed')),
  CONSTRAINT uq_answer_feedback_message UNIQUE (message_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_answer_feedback_created ON answer_feedback (created_at);
CREATE INDEX IF NOT EXISTS idx_answer_feedback_session ON answer_feedback (session_id, user_id);
