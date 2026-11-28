# PostgreSQL schema scripts (PostgreSQL 19 + pgvector 0.8.7)

The same tables as the Oracle scripts in `backend/sql/`, with the same table and column names, so the storage code maps 1:1.
**These scripts only create the schema.** The application still runs on Oracle (`DB_BACKEND=oracle`); no code uses
PostgreSQL yet. The Oracle scripts are untouched.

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

| # | Script | Creates | Oracle script |
|---|---|---|---|
| 1 | `01_departments_users.sql` | `departments`, `app_users` | `05_users_reset.sql` (first half) |
| 2 | `02_permissions_audit.sql` | `user_permissions`, `audit_log` | `05_users_reset.sql` (second half) |
| 3 | `03_documents.sql` | `documents`, `document_chunks` (vector + keyword indexes) | live tables + `03_text_index.sql` |
| 4 | `04_chat_history.sql` | `chat_sessions`, `chat_messages` | `07_chat_history.sql` |
| 5 | `05_chat_scopes.sql` | `attached_file_name`, `scope`, `scope_file_name` columns | `08_chat_scopes.sql` |
| 6 | `06_chat_attachments.sql` | `documents.origin`, `documents.chat_session_id` | `08_chat_attachments.sql` |
| 7 | `07_chat_sources.sql` | `search_in` columns (jsonb) | `10_chat_sources.sql` |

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
```

Every script can be run again: it only creates what is missing and prints `NOTICE: ... already exists, skipping`
(no errors, nothing is dropped, no data is touched). 3 must come before 6, 4 before 5 and 7, 1 before 2 and 4.

## Check

```sql
\dt                                    -- 8 tables
\di                                    -- idx_chunks_embedding (hnsw) and idx_chunks_tsv (gin) among them
SELECT extversion FROM pg_extension WHERE extname = 'vector';     -- 0.8.7
```

## Notes for the storage code (later)

* Vector search: `ORDER BY embedding <=> $1` (cosine distance; similarity = `1 - distance`).
  With a `WHERE` filter (the allowed documents) the HNSW index can return fewer rows than asked for; use
  `SET LOCAL hnsw.iterative_scan = relaxed_order;` (pgvector 0.8) in the search transaction.
* Keyword search: `chunk_tsv @@ to_tsquery('simple', ...)`, ranked with `ts_rank_cd(chunk_tsv, query)`.
* Flags that are 0/1 in Oracle (`is_active`, `must_change_password`, `success`, `is_deleted`, `answer_found`) are `boolean`.
* Identity columns are `GENERATED ALWAYS`: insert without the id and use `RETURNING <id>`.
