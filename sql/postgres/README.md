# PostgreSQL schema scripts (PostgreSQL 19 + pgvector 0.8.7)

The database schema of the application (the chatbot's own database). These scripts create the schema only; they never
drop anything and never touch data.

## Before you start

* Database `safety_ai`, role `safety_app` (the owner of the database), the `vector` extension already created by an administrator.
* Run every script **as `safety_app`**, not as `postgres`.
* **The database must use a Unicode-aware locale.** The keyword search uses a `tsvector` with the `simple` configuration, and in a
  database created with the `C` locale **Urdu words are silently dropped** from it (English still works). Check:

  ```sql
  SELECT to_tsvector('simple', 'safety قواعد rules');
  -- must return: 'rules':3 'safety':1 'قواعد':2      (if 'قواعد' is missing, the locale is wrong)
  SELECT datname, datlocprovider, datcollate FROM pg_database WHERE datname = 'safety_ai';
  ```

  A database created like this works (ICU locale; run as an administrator):
  `CREATE DATABASE safety_ai OWNER safety_app TEMPLATE template0 ENCODING 'UTF8' LOCALE_PROVIDER icu ICU_LOCALE 'en-US';`
  The `vector` extension is created in that database afterwards (`CREATE EXTENSION vector;` as an administrator).

## Run order

Run from `D:\ai_assitant`. `psql` is in `C:\Program Files\PostgreSQL\19\bin` (add it to PATH, or use the full path).
`-v ON_ERROR_STOP=1` stops at the first error. psql asks for the password of `safety_app`
(or set `$env:PGPASSWORD` for the session; never put it in a script).

| # | Script | Creates |
|---|---|---|
| 1 | `01_departments_users.sql` | `departments`, `app_users` |
| 2 | `02_permissions_audit.sql` | `user_permissions`, `audit_log` |
| 3 | `03_documents.sql` | `documents`, `document_chunks` (vector + keyword indexes) |
| 4 | `04_chat_history.sql` | `chat_sessions`, `chat_messages` |
| 5 | `05_chat_scopes.sql` | `attached_file_name`, `scope`, `scope_file_name` columns |
| 6 | `06_chat_attachments.sql` | `documents.origin`, `documents.chat_session_id` |
| 7 | `07_chat_sources.sql` | `search_in` columns (jsonb) |
| 8 | `08_more_suggestions.sql` | `chat_messages.more_rounds` ("What else can I ask?") |
| 9 | `09_example_questions.sql` | `example_questions` (welcome-screen examples written from the knowledge base) |
| 10 | `10_example_management.sql` | example questions: source, verified, hidden/shown, general questions, `example_removed` (removed questions are remembered) |
| 11 | `11_login_sessions.sql` | `login_sessions` (last activity of every login: the server-side idle logout) |
| 12 | `12_trigram.sql` | extension `pg_trgm` and its index on the chunk text (typo-tolerant search) |
| 13 | `13_number_check.sql` | `chat_messages.number_check` (what the number check found wrong in an answer) |
| 14 | `14_feedback.sql` | `answer_feedback` (thumbs up / down on answers and their review) |

```powershell
cd D:\ai_assitant
$psql = "C:\Program Files\PostgreSQL\19\bin\psql.exe"
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\01_departments_users.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\02_permissions_audit.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\03_documents.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\04_chat_history.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\05_chat_scopes.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\06_chat_attachments.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\07_chat_sources.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\08_more_suggestions.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\09_example_questions.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\10_example_management.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\11_login_sessions.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\12_trigram.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\13_number_check.sql
& $psql -h localhost -p 5432 -U safety_app -d safety_ai -v ON_ERROR_STOP=1 -f backend\sql\postgres\14_feedback.sql
```

Every script can be run again: it only creates what is missing and prints `NOTICE: ... already exists, skipping`
(no errors, nothing is dropped, no data is touched). 3 must come before 6, 4 before 5 and 7, 1 before 2 and 4.

## Check

```sql
\dt                                    -- 8 tables
\di                                    -- idx_chunks_embedding (hnsw) and idx_chunks_tsv (gin) among them
SELECT extversion FROM pg_extension WHERE extname = 'vector';     -- 0.8.7
```

## Notes for the storage code

* Vector search: `ORDER BY embedding <=> $1` (cosine distance; similarity = `1 - distance`).
  With a `WHERE` filter (the allowed documents) the HNSW index can return fewer rows than asked for; use
  `SET LOCAL hnsw.iterative_scan = relaxed_order;` (pgvector 0.8) in the search transaction.
* Keyword search: `chunk_tsv @@ websearch_to_tsquery('simple', ...)`, ranked with `ts_rank_cd(chunk_tsv, query, 32)`.
* Identity columns are `GENERATED ALWAYS`: insert without the id and use `RETURNING <id>`.
