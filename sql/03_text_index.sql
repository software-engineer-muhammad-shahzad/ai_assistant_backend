-- ============================================================================
-- 03_text_index.sql  -  Oracle Text index for keyword (BM25-style) search
--
-- Run as: safety_offline_db   (needs the CTXAPP role and EXECUTE on CTX_DDL,
--                              which are already granted)
-- Run in: SQL Developer, as a script (F5 / "Run Script"), NOT as a single statement.
--
-- It is safe to run again: an existing preference is ignored. If the index
-- already exists, the CREATE INDEX will fail with ORA-00955 - that is fine, it
-- means this script was already applied. To rebuild it, first run:
--     DROP INDEX idx_chunks_text;
-- ============================================================================

-- 1. Lexer: how text is split into words.
--    WORLD_LEXER handles several languages in the same column (English and Urdu).
--    The preference is created inside a block that ignores "already exists".
BEGIN
  CTX_DDL.CREATE_PREFERENCE('safety_lexer', 'WORLD_LEXER');
EXCEPTION
  WHEN OTHERS THEN
    -- DRG-10701: preference already exists  -> nothing to do
    IF SQLCODE = -20000 AND INSTR(SQLERRM, 'DRG-10701') > 0 THEN
      NULL;
    ELSE
      RAISE;
    END IF;
END;
/

-- 2. Text index on the chunk text.
--    SYNC (ON COMMIT): new chunks become searchable right after the ingestion
--    commits, so uploaded documents can be found by keyword immediately.
--
--    NOTE for very large bulk imports (thousands of documents at once):
--    syncing on every commit can be slow. In that case create the index with
--        SYNC (EVERY "FREQ=MINUTELY;INTERVAL=5")
--    or leave it on MANUAL and run, after the import,
--        EXEC CTX_DDL.SYNC_INDEX('idx_chunks_text');
--    (Optimize now and then with CTX_DDL.OPTIMIZE_INDEX('idx_chunks_text','FULL').)
CREATE INDEX idx_chunks_text
  ON document_chunks (chunk_text)
  INDEXTYPE IS CTXSYS.CONTEXT
  PARAMETERS ('LEXER safety_lexer SYNC (ON COMMIT)');

-- 3. Check (optional): both should return rows once the index exists.
-- SELECT index_name, index_type, status FROM user_indexes WHERE index_name = 'IDX_CHUNKS_TEXT';
-- SELECT COUNT(*) FROM document_chunks WHERE CONTAINS(chunk_text, '{noise}', 1) > 0;
