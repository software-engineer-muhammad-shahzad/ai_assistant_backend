-- ============================================================================
-- 05_users_reset.sql  -  CLEAN RESET of the 4 user-related tables
--
-- Run as : safety_offline_db        Run in: SQL Developer, as a script (F5)
--
-- WARNING: this DROPS and recreates USER_PERMISSIONS, AUDIT_LOG, APP_USERS and
-- DEPARTMENTS. All users, permissions and audit rows are deleted. Use it only
-- while there are no real users yet. Safe to run again (it starts with a reset).
--
-- It never touches DOCUMENTS, DOCUMENT_CHUNKS, IDX_CHUNKS_TEXT, the DR tables
-- or the safety_lexer preference.
--
-- All times in these tables are UTC (the application writes them in UTC).
-- After it finishes, create the first admin:
--     backend\venv\Scripts\python.exe -m backend.auth.create_admin
-- ============================================================================

PROMPT
PROMPT ##### 05_users_reset.sql - if you see this line, you are running the CLEAN RESET script #####

PROMPT
PROMPT Step 1 of 9: drop USER_PERMISSIONS (if it exists)
BEGIN EXECUTE IMMEDIATE 'DROP TABLE user_permissions CASCADE CONSTRAINTS PURGE'; EXCEPTION WHEN OTHERS THEN IF SQLCODE != -942 THEN RAISE; END IF; END;
/

PROMPT Step 2 of 9: drop AUDIT_LOG (if it exists)
BEGIN EXECUTE IMMEDIATE 'DROP TABLE audit_log CASCADE CONSTRAINTS PURGE'; EXCEPTION WHEN OTHERS THEN IF SQLCODE != -942 THEN RAISE; END IF; END;
/

PROMPT Step 3 of 9: drop APP_USERS (if it exists)
BEGIN EXECUTE IMMEDIATE 'DROP TABLE app_users CASCADE CONSTRAINTS PURGE'; EXCEPTION WHEN OTHERS THEN IF SQLCODE != -942 THEN RAISE; END IF; END;
/

PROMPT Step 4 of 9: drop DEPARTMENTS (if it exists)
BEGIN EXECUTE IMMEDIATE 'DROP TABLE departments CASCADE CONSTRAINTS PURGE'; EXCEPTION WHEN OTHERS THEN IF SQLCODE != -942 THEN RAISE; END IF; END;
/

PROMPT Step 5 of 9: create DEPARTMENTS
CREATE TABLE departments (
  department_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name          VARCHAR2(150) NOT NULL,
  is_active     NUMBER(1) DEFAULT 1 NOT NULL,
  CONSTRAINT uq_departments_name   UNIQUE (name),
  CONSTRAINT ck_departments_active CHECK (is_active IN (0, 1))
);

PROMPT Step 6 of 9: create APP_USERS
CREATE TABLE app_users (
  user_id              NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  username             VARCHAR2(100) NOT NULL,
  first_name           VARCHAR2(100) NOT NULL,
  last_name            VARCHAR2(100) NOT NULL,
  employee_no          VARCHAR2(50)  NOT NULL,
  department_id        NUMBER        NOT NULL,
  designation          VARCHAR2(150) NOT NULL,
  password_hash        VARCHAR2(255) NOT NULL,
  role                 VARCHAR2(10)  DEFAULT 'USER' NOT NULL,
  is_active            NUMBER(1)     DEFAULT 1 NOT NULL,
  must_change_password NUMBER(1)     DEFAULT 1 NOT NULL,
  password_changed_at  TIMESTAMP,
  failed_attempts      NUMBER        DEFAULT 0 NOT NULL,
  locked_until         TIMESTAMP,
  account_expires_at   TIMESTAMP,
  created_by           NUMBER,
  created_at           TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL,
  updated_at           TIMESTAMP,
  last_login_at        TIMESTAMP,
  notes                VARCHAR2(1000),
  CONSTRAINT uq_app_users_username UNIQUE (username),
  CONSTRAINT uq_app_users_empno    UNIQUE (employee_no),
  CONSTRAINT ck_app_users_role     CHECK (role IN ('ADMIN', 'USER')),
  CONSTRAINT ck_app_users_active   CHECK (is_active IN (0, 1)),
  CONSTRAINT ck_app_users_mustchg  CHECK (must_change_password IN (0, 1)),
  CONSTRAINT ck_app_users_username CHECK (username = LOWER(username)),
  CONSTRAINT ck_app_users_sync     CHECK (username = employee_no),
  CONSTRAINT fk_app_users_dept     FOREIGN KEY (department_id) REFERENCES departments (department_id)
);

PROMPT Step 7 of 9: create USER_PERMISSIONS
CREATE TABLE user_permissions (
  grant_id    NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  user_id     NUMBER        NOT NULL,
  permission  VARCHAR2(30)  NOT NULL,
  granted_by  NUMBER        NOT NULL,
  granted_at  TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL,
  valid_from  TIMESTAMP     NOT NULL,
  valid_until TIMESTAMP     NOT NULL,
  reason      VARCHAR2(500),
  revoked_at  TIMESTAMP,
  revoked_by  NUMBER,
  CONSTRAINT ck_perm_name    CHECK (permission IN ('MANAGE_KNOWLEDGE')),
  CONSTRAINT ck_perm_period  CHECK (valid_until > valid_from),
  CONSTRAINT fk_perm_user    FOREIGN KEY (user_id)    REFERENCES app_users (user_id),
  CONSTRAINT fk_perm_granter FOREIGN KEY (granted_by) REFERENCES app_users (user_id),
  CONSTRAINT fk_perm_revoker FOREIGN KEY (revoked_by) REFERENCES app_users (user_id)
);

PROMPT Step 8 of 9: create AUDIT_LOG (no foreign keys on purpose: audit rows outlive what they describe)
CREATE TABLE audit_log (
  audit_id    NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  event_time  TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL,
  user_id     NUMBER,
  username    VARCHAR2(100),
  user_role   VARCHAR2(10),
  action      VARCHAR2(50)  NOT NULL,
  target_type VARCHAR2(30),
  target_id   VARCHAR2(100),
  success     NUMBER(1)     DEFAULT 1 NOT NULL,
  details     CLOB,
  ip_address  VARCHAR2(64),
  user_agent  VARCHAR2(400),
  CONSTRAINT ck_audit_success CHECK (success IN (0, 1)),
  CONSTRAINT ck_audit_details CHECK (details IS JSON)
);

PROMPT Step 9 of 9: create the indexes
CREATE INDEX idx_perm_user_until   ON user_permissions (user_id, valid_until);
CREATE INDEX idx_audit_user_time   ON audit_log (user_id, event_time);
CREATE INDEX idx_audit_action_time ON audit_log (action, event_time);
CREATE INDEX idx_audit_time        ON audit_log (event_time);

PROMPT
PROMPT 05 reset completed

SELECT table_name FROM user_tables WHERE table_name IN ('APP_USERS','DEPARTMENTS','USER_PERMISSIONS','AUDIT_LOG') ORDER BY 1;

SELECT column_name, data_type FROM user_tab_columns WHERE table_name = 'APP_USERS' ORDER BY column_id;
