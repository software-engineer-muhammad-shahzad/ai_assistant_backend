-- ============================================================================
-- 02_permissions_audit.sql  -  USER_PERMISSIONS and AUDIT_LOG   (PostgreSQL 19)
--
-- Oracle equivalent: the second half of 05_users_reset.sql
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 01_departments_users.sql
-- Safe to run again: every statement uses IF NOT EXISTS, nothing is dropped.
-- AUDIT_LOG has no foreign keys on purpose: audit rows outlive what they describe.
-- AUDIT_LOG.details is jsonb (Oracle: CLOB with an IS JSON check; jsonb only holds valid JSON).
-- ============================================================================

CREATE TABLE IF NOT EXISTS user_permissions (
  grant_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  user_id     bigint       NOT NULL,
  permission  varchar(30)  NOT NULL,
  granted_by  bigint       NOT NULL,
  granted_at  timestamptz  NOT NULL DEFAULT now(),
  valid_from  timestamptz  NOT NULL,
  valid_until timestamptz  NOT NULL,
  reason      varchar(500),
  revoked_at  timestamptz,
  revoked_by  bigint,
  CONSTRAINT ck_perm_name    CHECK (permission IN ('MANAGE_KNOWLEDGE')),
  CONSTRAINT ck_perm_period  CHECK (valid_until > valid_from),
  CONSTRAINT fk_perm_user    FOREIGN KEY (user_id)    REFERENCES app_users (user_id),
  CONSTRAINT fk_perm_granter FOREIGN KEY (granted_by) REFERENCES app_users (user_id),
  CONSTRAINT fk_perm_revoker FOREIGN KEY (revoked_by) REFERENCES app_users (user_id)
);

CREATE TABLE IF NOT EXISTS audit_log (
  audit_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  event_time  timestamptz  NOT NULL DEFAULT now(),
  user_id     bigint,
  username    varchar(100),
  user_role   varchar(10),
  action      varchar(50)  NOT NULL,
  target_type varchar(30),
  target_id   varchar(100),
  success     boolean      NOT NULL DEFAULT true,
  details     jsonb,
  ip_address  varchar(64),
  user_agent  varchar(400)
);

CREATE INDEX IF NOT EXISTS idx_perm_user_until   ON user_permissions (user_id, valid_until);
CREATE INDEX IF NOT EXISTS idx_audit_user_time   ON audit_log (user_id, event_time);
CREATE INDEX IF NOT EXISTS idx_audit_action_time ON audit_log (action, event_time);
CREATE INDEX IF NOT EXISTS idx_audit_time        ON audit_log (event_time);
