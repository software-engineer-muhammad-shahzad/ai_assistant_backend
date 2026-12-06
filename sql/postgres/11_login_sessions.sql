-- ============================================================================
-- 11_login_sessions.sql  -  LOGIN_SESSIONS   (PostgreSQL 19)
--
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 01_departments_users.sql
-- Safe to run again: every statement uses IF NOT EXISTS, nothing is dropped.
-- One row per login. The server checks last_activity_at on every request, so a session that was idle for longer than
-- IDLE_TIMEOUT_MINUTES stops working even when the browser was closed or the laptop slept. A real delete of a user
-- (only possible for a user with no history) removes the rows of the user's sessions with it.
-- Everybody who is logged in when this is applied must log in again once.
-- ============================================================================

CREATE TABLE IF NOT EXISTS login_sessions (
  session_id       varchar(64)  PRIMARY KEY,
  user_id          bigint       NOT NULL,
  created_at       timestamptz  NOT NULL DEFAULT now(),
  last_activity_at timestamptz  NOT NULL DEFAULT now(),
  CONSTRAINT fk_login_sessions_user FOREIGN KEY (user_id) REFERENCES app_users (user_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_login_sessions_user ON login_sessions (user_id);
