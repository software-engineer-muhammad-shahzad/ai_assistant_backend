-- ============================================================================
-- 09_example_questions.sql  -  example questions for the welcome screen   (PostgreSQL 19)
--
-- Run as : safety_app (NOT postgres)      Database: safety_ai      Run after 03_documents.sql
-- Safe to run again: IF NOT EXISTS skips what exists.
--
-- When a knowledge-base document is indexed, the chat model writes a few example questions about it; only the ones the normal
-- search answers from that same document are kept here. A new chat shows 4 of them at random. The questions of a document are
-- deleted with it (ON DELETE CASCADE), also when it is replaced (a new upload of the same file is a new document).
-- ============================================================================

CREATE TABLE IF NOT EXISTS example_questions (
  question_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  doc_id      bigint        NOT NULL,
  question    varchar(500)  NOT NULL,
  language    varchar(10)   NOT NULL DEFAULT 'en',
  best_score  real,                                  -- the best reranker score the question reached when it was checked
  active      boolean       NOT NULL DEFAULT true,
  created_at  timestamptz   NOT NULL DEFAULT now(),
  CONSTRAINT fk_examples_doc FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_examples_doc    ON example_questions (doc_id);
CREATE INDEX IF NOT EXISTS idx_examples_active ON example_questions (active) WHERE active;
