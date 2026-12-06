-- ============================================================================
-- 10_example_management.sql  -  manage the example questions (admin)   (PostgreSQL 19)
--
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 09_example_questions.sql
-- Safe to run again: IF NOT EXISTS / the checks below skip what is already done.
--
--   example_questions.doc_id may be empty: a "general" question that is not tied to one document
--   example_questions.source   'auto' (written by the model) or 'manual' (typed by an administrator; an automatic rebuild never touches it)
--   example_questions.verified false when an administrator saved a question that the search could not confirm
--   example_removed            every question removed from a document, so an automatic rebuild never writes it again
-- ============================================================================

ALTER TABLE example_questions ALTER COLUMN doc_id DROP NOT NULL;
ALTER TABLE example_questions ADD COLUMN IF NOT EXISTS source     varchar(10) NOT NULL DEFAULT 'auto';
ALTER TABLE example_questions ADD COLUMN IF NOT EXISTS verified   boolean     NOT NULL DEFAULT true;
ALTER TABLE example_questions ADD COLUMN IF NOT EXISTS updated_at timestamptz;

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'ck_examples_source') THEN
    ALTER TABLE example_questions ADD CONSTRAINT ck_examples_source CHECK (source IN ('auto', 'manual'));
  END IF;
END
$$;

CREATE TABLE IF NOT EXISTS example_removed (
  removed_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  doc_id     bigint        NOT NULL,
  question   varchar(500)  NOT NULL,
  removed_at timestamptz   NOT NULL DEFAULT now(),
  CONSTRAINT fk_removed_doc FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_removed_doc ON example_removed (doc_id);
