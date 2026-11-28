-- ============================================================================
-- 01_departments_users.sql  -  DEPARTMENTS and APP_USERS   (PostgreSQL 19)
--
-- Oracle equivalent: the first half of 05_users_reset.sql
-- Run as : safety_app (NOT postgres)      Database: safety_ai
-- Safe to run again: every statement uses IF NOT EXISTS, nothing is dropped.
-- Times are timestamptz (the application writes UTC). Oracle NUMBER(1) flags are boolean here, so the
-- Oracle "CHECK (x IN (0, 1))" constraints are not needed (a boolean cannot hold anything else).
-- ============================================================================

CREATE TABLE IF NOT EXISTS departments (
  department_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name          varchar(150) NOT NULL,
  is_active     boolean      NOT NULL DEFAULT true,
  CONSTRAINT uq_departments_name UNIQUE (name)
);

CREATE TABLE IF NOT EXISTS app_users (
  user_id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  username             varchar(100)  NOT NULL,
  first_name           varchar(100)  NOT NULL,
  last_name            varchar(100)  NOT NULL,
  employee_no          varchar(50)   NOT NULL,
  department_id        bigint        NOT NULL,
  designation          varchar(150)  NOT NULL,
  password_hash        varchar(255)  NOT NULL,
  role                 varchar(10)   NOT NULL DEFAULT 'USER',
  is_active            boolean       NOT NULL DEFAULT true,
  must_change_password boolean       NOT NULL DEFAULT true,
  password_changed_at  timestamptz,
  failed_attempts      integer       NOT NULL DEFAULT 0,
  locked_until         timestamptz,
  account_expires_at   timestamptz,
  created_by           bigint,
  created_at           timestamptz   NOT NULL DEFAULT now(),
  updated_at           timestamptz,
  last_login_at        timestamptz,
  notes                varchar(1000),
  CONSTRAINT uq_app_users_username UNIQUE (username),
  CONSTRAINT uq_app_users_empno    UNIQUE (employee_no),
  CONSTRAINT ck_app_users_role     CHECK (role IN ('ADMIN', 'USER')),
  CONSTRAINT ck_app_users_username CHECK (username = lower(username)),
  CONSTRAINT ck_app_users_sync     CHECK (username = employee_no),
  CONSTRAINT fk_app_users_dept     FOREIGN KEY (department_id) REFERENCES departments (department_id)
);

-- New in PostgreSQL: a foreign key column is not indexed automatically (the user list and the audit log filter by department).
CREATE INDEX IF NOT EXISTS idx_app_users_dept ON app_users (department_id);
