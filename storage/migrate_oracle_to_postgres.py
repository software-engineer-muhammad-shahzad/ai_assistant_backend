"""Migration of the chatbot's data from Oracle to PostgreSQL (same IDs). Step 4d-1: the READ-ONLY check.

    python -m backend.storage.migrate_oracle_to_postgres check       (works while DB_BACKEND=oracle)
    python -m backend.storage.migrate_oracle_to_postgres run         (not implemented yet)
    python -m backend.storage.migrate_oracle_to_postgres verify      (not implemented yet)

`check` reads both databases and prints a report; exit code 0 = READY, 1 = something blocks the later "run".

It never writes: every statement it sends goes through _query(), which accepts only SELECT and SHOW. No password or secret is printed (error texts are scrubbed), and no row
content is shown: only counts, ids and times.

The Oracle table names come from backend/storage/oracle/tables.py at the time of the call (the tests point them at their
scratch tables); PostgreSQL is reached with the PG_* settings through backend/storage/postgres/connection.py.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from datetime import timedelta

from backend.core.config import settings
from backend.storage.oracle import tables as T

# (name in PostgreSQL, attribute of oracle/tables.py, identity column)
TABLES = (
    ("departments", "DEPARTMENTS", "department_id"),
    ("app_users", "USERS", "user_id"),
    ("user_permissions", "GRANTS", "grant_id"),
    ("audit_log", "AUDIT", "audit_id"),
    ("documents", "DOCUMENTS", "doc_id"),
    ("document_chunks", "CHUNKS", "chunk_id"),
    ("chat_sessions", "CHAT_SESSIONS", "session_id"),
    ("chat_messages", "CHAT_MESSAGES", "message_id"),
)
# the foreign keys of the PostgreSQL schema: (child table, child column, parent table, parent column)
FOREIGN_KEYS = (
    ("app_users", "department_id", "departments", "department_id"),
    ("user_permissions", "user_id", "app_users", "user_id"),
    ("user_permissions", "granted_by", "app_users", "user_id"),
    ("user_permissions", "revoked_by", "app_users", "user_id"),
    ("chat_sessions", "user_id", "app_users", "user_id"),
    ("chat_messages", "session_id", "chat_sessions", "session_id"),
    ("document_chunks", "doc_id", "documents", "doc_id"),
)
JSON_COLUMNS = (
    ("audit_log", "details"), ("chat_messages", "used_sources"), ("chat_messages", "other_sources"),
    ("chat_messages", "followups"), ("chat_messages", "search_in"), ("chat_sessions", "search_in"),
)
SERVER_CLOCK_COLUMNS = ("documents.uploaded_at", "documents.indexed_at", "document_chunks.created_at")
UPLOAD_ACTIONS = ("DOC_UPLOAD", "DOC_REPLACE", "DOC_REINDEX")      # the audit actions that (re)create a document row
TEXT_TYPES = ("VARCHAR2", "NVARCHAR2", "CHAR", "NCHAR", "CLOB", "NCLOB")
EMBEDDING_DIMENSIONS = 1024


@dataclass
class Report:
    lines: list[str] = field(default_factory=list)
    blockers: list[tuple[str, str]] = field(default_factory=list)      # (what is wrong, what "run" must do)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    facts: dict = field(default_factory=dict)                          # the numbers, for tests and for the later steps

    def add(self, text: str = "") -> None:
        self.lines.append(text)

    def title(self, text: str) -> None:
        self.add()
        self.add(text)
        self.add("-" * len(text))

    def block(self, what: str, action: str) -> None:
        self.blockers.append((what, action))
        self.add(f"  BLOCKER: {what}")

    def warn(self, what: str, action: str) -> None:
        self.warnings.append((what, action))
        self.add(f"  WARNING: {what}")

    @property
    def ready(self) -> bool:
        return not self.blockers

    def text(self) -> str:
        return "\n".join(self.lines)


def _scrub(text: str) -> str:
    """An error text without any secret value."""
    for secret in (settings.oracle_password, settings.pg_password, settings.jwt_secret):
        if secret:
            text = text.replace(secret, "***")
    return text


def _error(exc: BaseException) -> str:
    first = str(exc).strip().splitlines()
    return _scrub(f"{type(exc).__name__}: {first[0] if first else ''}")[:300]


def _query(cur, sql: str, params=None) -> None:
    """The ONLY way this module sends a statement that touches data: anything that is not a query is refused."""
    if not sql.lstrip().upper().startswith(("SELECT", "SHOW")):
        raise RuntimeError("the migration check may only read")
    if params is None:
        cur.execute(sql)
    else:
        cur.execute(sql, params)


def _select(cur, sql: str, params=None) -> list[tuple]:
    _query(cur, sql, params)
    return cur.fetchall()


def _text(value):
    """The stored text of a CLOB (the driver may hand over a LOB locator)."""
    return value.read() if hasattr(value, "read") else value


def _one(cur, sql: str, params=None):
    return _select(cur, sql, params)[0][0]


def _names() -> dict[str, str]:
    return {name: getattr(T, attribute) for name, attribute, _ in TABLES}


# ====================================================================== A. Oracle

def check_oracle(report: Report) -> None:
    report.title("A. Oracle (source)")
    from backend.storage.oracle.connection import get_connection
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                columns = _oracle_columns(report, cur)
                _counts(report, cur, columns)
                _character_set(report, cur)
                _time_zones(report, cur, columns)
                _nul_characters(report, cur, columns)
                _json_columns(report, cur, columns)
                _orphans(report, cur, columns)
                _embeddings(report, cur, columns)
    except Exception as exc:
        report.block(f"Oracle could not be checked: {_error(exc)}", "make Oracle reachable and run the check again")


def _oracle_columns(report: Report, cur) -> dict[str, dict]:
    """{table: {column (lower case): {"type", "nullable", "chars"}}} for the tables that exist."""
    found: dict[str, dict] = {}
    for name, actual in _names().items():
        rows = _select(cur, "SELECT column_name, data_type, nullable, char_length FROM user_tab_columns "
                            "WHERE table_name = :t ORDER BY column_id", {"t": actual.upper()})
        if rows:
            found[name] = {c.lower(): {"type": t, "nullable": n == "Y", "chars": int(l or 0)} for c, t, n, l in rows}
        else:
            report.block(f"the Oracle table {actual} does not exist", "create it (or fix the table names) before migrating")
    report.facts["oracle_columns"] = found
    return found


def _counts(report: Report, cur, columns) -> None:
    report.add("Rows and highest id:")
    counts, maxima = {}, {}
    for name, _, key in TABLES:
        if name not in columns:
            continue
        actual = _names()[name]
        count, highest = _select(cur, f"SELECT COUNT(*), MAX({key}) FROM {actual}")[0]
        counts[name], maxima[name] = int(count), None if highest is None else int(highest)
        shown = name if actual.lower() == name else f"{name} ({actual})"
        report.add(f"  {shown:<34} rows {counts[name]:>7}    max {key} = {'-' if highest is None else maxima[name]}")
    report.facts["oracle_counts"], report.facts["oracle_max_ids"] = counts, maxima


def _character_set(report: Report, cur) -> None:
    value = _one(cur, "SELECT value FROM nls_database_parameters WHERE parameter = 'NLS_CHARACTERSET'")
    report.facts["charset"] = value
    report.add(f"Character set: {value}")
    if value != "AL32UTF8":
        report.warn(f"the Oracle character set is {value}, not AL32UTF8",
                    "check Urdu and other non-English text row by row after copying")


def _hours(delta: timedelta) -> float:
    return round(delta.total_seconds() / 3600, 2)


def _time_zones(report: Report, cur, columns) -> None:
    database_zone, session_zone = _select(cur, "SELECT DBTIMEZONE, SESSIONTIMEZONE FROM dual")[0]
    as_asked = _hours(_one(cur, "SELECT SYSTIMESTAMP - SYS_EXTRACT_UTC(SYSTIMESTAMP) FROM dual"))
    # what SYSTIMESTAMP puts into a TIMESTAMP column is the server's wall clock: compare that wall clock with UTC
    stored = _hours(_one(cur, "SELECT CAST(SYSTIMESTAMP AS TIMESTAMP) - SYS_EXTRACT_UTC(SYSTIMESTAMP) FROM dual"))
    stored = round(stored * 4) / 4                                  # time zones are multiples of 15 minutes
    report.add(f"Time zone: DBTIMEZONE {database_zone}, SESSIONTIMEZONE {session_zone}")
    report.add(f"  SYSTIMESTAMP - SYS_EXTRACT_UTC(SYSTIMESTAMP)                    = {as_asked:+.2f} h")
    report.add(f"  server clock as stored in a TIMESTAMP column, compared with UTC  = {stored:+.2f} h")
    report.add(f"  Written with SYSTIMESTAMP (the Oracle server clock): {', '.join(SERVER_CLOCK_COLUMNS)}.")
    report.add("  Every other time (users, permissions, audit log, chats, documents.expires_at) is written as UTC by Python.")
    report.facts["server_offset_hours"] = stored

    differences = _upload_differences(report, cur, columns)
    report.facts["upload_differences_hours"] = differences
    typical = statistics.median(differences) if differences else None
    if stored:
        report.warn(f"the server clock is {stored:+.2f} h from UTC, so {', '.join(SERVER_CLOCK_COLUMNS)} are not UTC",
                    f"subtract {stored:+.2f} h from those 3 columns while copying (all other times are copied unchanged)")
    if typical is not None and abs(typical - stored) > 0.5:
        report.warn(f"documents.uploaded_at differs from the audit log by {typical:+.2f} h (typical), but the server clock "
                    f"offset is {stored:+.2f} h", "decide the shift for the 3 server-clock columns by hand before copying "
                    "(the server time zone may have changed since the rows were written)")
    if differences and (max(differences) - min(differences)) > 0.5:
        report.warn(f"the upload time differences are not all alike ({min(differences):+.2f} h to {max(differences):+.2f} h)",
                    "look at these documents before applying one shift to all rows")
    if not differences and report.facts.get("oracle_counts", {}).get("documents"):
        report.add("  No document could be matched with an upload in the audit log: the offset above is the only evidence.")


def _upload_differences(report: Report, cur, columns) -> list[float]:
    """uploaded_at minus the audit time of the upload, in hours, for up to 5 documents."""
    if "documents" not in columns or "audit_log" not in columns:
        return []
    names = _names()
    kinds = _select(cur, f"SELECT DISTINCT action, target_type FROM {names['audit_log']} ORDER BY 1, 2")
    report.add("  Audit action / target_type pairs in use: " + (", ".join(f"{a}/{t or '-'}" for a, t in kinds) or "none"))
    actions = ", ".join(f"'{a}'" for a in UPLOAD_ACTIONS)
    events = _select(cur, f"SELECT event_time, action, username, TO_CLOB(details) FROM {names['audit_log']} "
                          f"WHERE action IN ({actions}) AND target_type = 'DOCUMENT' AND success = 1 ORDER BY event_time DESC")
    latest: dict[tuple, tuple] = {}
    for when, action, username, details in events:
        try:
            data = json.loads(_text(details) or "{}")
        except (ValueError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        source = data.get("source_type")
        key = (data.get("file_name"), source, username if source == "USER_UPLOAD" else None)
        latest.setdefault(key, (when, action))                       # newest first: the upload the current row comes from
    documents = _select(cur, f"SELECT doc_id, file_name, source_type, owner_user, uploaded_at FROM {names['documents']} "
                             "ORDER BY uploaded_at DESC")
    differences: list[float] = []
    report.add("  uploaded_at compared with the audit time of the same upload (newest documents, at most 5):")
    for doc_id, file_name, source, owner, uploaded in documents:
        match = latest.get((file_name, source, owner if source == "USER_UPLOAD" else None))
        if match is None:
            continue
        difference = _hours(uploaded - match[0])
        differences.append(difference)
        report.add(f"    doc_id {int(doc_id):>6}  uploaded_at {uploaded:%Y-%m-%d %H:%M:%S}  {match[1]:<11} "
                   f"{match[0]:%Y-%m-%d %H:%M:%S}  difference {difference:+.2f} h")
        if len(differences) == 5:
            break
    if not differences:
        report.add("    (none could be matched)")
    return differences


def _nul_characters(report: Report, cur, columns) -> None:
    found, checked = {}, 0
    for name, table_columns in columns.items():
        for column, info in table_columns.items():
            if info["type"] in TEXT_TYPES:
                checked += 1
                count = int(_one(cur, f"SELECT COUNT(*) FROM {_names()[name]} WHERE INSTR({column}, CHR(0)) > 0"))
                if count:
                    found[f"{name}.{column}"] = count
    report.facts["nul"], report.facts["text_columns_checked"] = found, checked
    report.add(f"NUL characters (CHR(0)): {checked} text / CLOB columns checked, {len(found)} with NULs")
    for column, count in found.items():
        report.warn(f"{column}: {count} row(s) contain a NUL character (PostgreSQL refuses it)",
                    f"remove the NUL characters from {column} while copying")


def _walk_problem(value) -> str | None:
    """Why jsonb would refuse this parsed JSON value: a NUL character or a lone surrogate in a string or key."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if "\x00" in item:
                return "nul"
            if any("\ud800" <= ch <= "\udfff" for ch in item):
                return "invalid"
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return None


def _refuse_constant(name):
    raise ValueError(f"{name} is not JSON")


def _json_columns(report: Report, cur, columns) -> None:
    report.add("JSON columns (must be valid JSON and free of \\u0000 for jsonb):")
    bad, nul = {}, {}
    for name, column in JSON_COLUMNS:
        if column not in columns.get(name, {}):
            continue
        key = dict((n, k) for n, _, k in TABLES)[name]
        cur.arraysize = 500
        # TO_CLOB: read the stored TEXT (a column with an IS JSON check would otherwise be decoded by the driver)
        _query(cur, f"SELECT {key}, TO_CLOB({column}) FROM {_names()[name]} WHERE {column} IS NOT NULL")
        total = invalid = with_nul = 0
        examples: list[int] = []
        while rows := cur.fetchmany(500):
            for row_id, value in rows:
                text = _text(value)
                total += 1
                problem = None
                if isinstance(text, str):
                    try:
                        problem = _walk_problem(json.loads(text, parse_constant=_refuse_constant))
                    except (ValueError, RecursionError):
                        problem = "nul" if "\x00" in text else "invalid"
                else:
                    problem = _walk_problem(text)
                if problem == "invalid":
                    invalid += 1
                elif problem == "nul":
                    with_nul += 1
                if problem and len(examples) < 5:
                    examples.append(int(row_id))
        label = f"{name}.{column}"
        report.add(f"  {label:<28} values {total:>7}    not parseable {invalid}    with \\u0000 {with_nul}"
                   + (f"    e.g. {key} {examples}" if examples else ""))
        if invalid:
            bad[label] = invalid
            report.block(f"{label}: {invalid} value(s) are not valid JSON for jsonb", f"repair or empty these {label} values")
        if with_nul:
            nul[label] = with_nul
            report.warn(f"{label}: {with_nul} value(s) contain \\u0000", f"remove \\u0000 from {label} while copying")
    report.facts["json_invalid"], report.facts["json_nul"] = bad, nul


def _orphans(report: Report, cur, columns) -> None:
    report.add("Rows that break a foreign key of the PostgreSQL schema:")
    found = {}
    for child, column, parent, parent_key in FOREIGN_KEYS:
        if child not in columns or parent not in columns:
            continue
        names = _names()
        count = int(_one(cur, f"SELECT COUNT(*) FROM {names[child]} c WHERE c.{column} IS NOT NULL AND NOT EXISTS "
                              f"(SELECT 1 FROM {names[parent]} p WHERE p.{parent_key} = c.{column})"))
        found[f"{child}.{column}"] = count
        report.add(f"  {child + '.' + column:<30} -> {parent + '.' + parent_key:<28} {count}")
        if count:
            report.block(f"{child}.{column}: {count} row(s) point to a {parent} row that does not exist",
                         f"fix or leave out these {child} rows (PostgreSQL rejects them)")
    report.facts["orphans"] = found


def _embeddings(report: Report, cur, columns) -> None:
    if "document_chunks" not in columns:
        return
    wrong = int(_one(cur, f"SELECT COUNT(*) FROM {_names()['document_chunks']} WHERE embedding IS NULL "
                          f"OR VECTOR_DIMENSION_COUNT(embedding) <> {EMBEDDING_DIMENSIONS}"))
    report.facts["wrong_embeddings"] = wrong
    report.add(f"Embeddings that do not have {EMBEDDING_DIMENSIONS} dimensions (or are empty): {wrong}")
    if wrong:
        report.block(f"{wrong} chunk(s) have an embedding that is not vector({EMBEDDING_DIMENSIONS})",
                     "re-index those documents before copying")


# ====================================================================== B. PostgreSQL

def check_postgres(report: Report) -> None:
    report.title("B. PostgreSQL (target)")
    report.add(f"Server {settings.pg_host}:{settings.pg_port}, database {settings.pg_database}, user {settings.pg_user}")
    try:
        from backend.storage.postgres.connection import transaction
        with transaction() as conn:
            cur = conn.cursor()
            _pg_server(report, cur)
            columns = _pg_columns(report, cur)
            _pg_counts(report, cur, columns)
            _pg_urdu(report, cur)
            _pg_identity(report, columns)
            _pg_indexes(report, cur)
            _pg_foreign_keys(report, cur)
    except Exception as exc:
        report.block(f"PostgreSQL could not be checked: {_error(exc)}",
                     "make PostgreSQL reachable with the PG_* settings and run the check again")


def _pg_server(report: Report, cur) -> None:
    version = _one(cur, "SHOW server_version")
    extension = _select(cur, "SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    report.facts["pg_version"], report.facts["vector_version"] = version, extension[0][0] if extension else None
    report.add(f"Connected. Server version {version}; vector extension {extension[0][0] if extension else 'NOT INSTALLED'}")
    if not extension:
        report.block("the vector extension is not created in the database", "CREATE EXTENSION vector (as an administrator)")


def _pg_columns(report: Report, cur) -> dict[str, dict]:
    columns: dict[str, dict] = {}
    for table, column, data_type, nullable, length, default, identity, generation, generated in _select(
            cur, "SELECT table_name, column_name, data_type, is_nullable, character_maximum_length, column_default, "
                 "is_identity, identity_generation, is_generated FROM information_schema.columns "
                 "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position"):
        columns.setdefault(table, {})[column] = {
            "type": data_type, "nullable": nullable == "YES", "chars": length, "default": default,
            "identity": identity == "YES", "generation": generation, "generated": generated == "ALWAYS"}
    oracle = report.facts.get("oracle_columns", {})
    report.add("Tables and columns (Oracle compared with PostgreSQL):")
    for name, _, _ in TABLES:
        if name not in columns:
            report.block(f"the PostgreSQL table {name} does not exist", "run the scripts in backend/sql/postgres")
            continue
        if name not in oracle:
            continue
        missing_pg = sorted(set(oracle[name]) - set(columns[name]))
        extra_pg = sorted(c for c in set(columns[name]) - set(oracle[name]) if not columns[name][c]["generated"])
        generated = sorted(c for c in columns[name] if columns[name][c]["generated"])
        note = f"  (filled by PostgreSQL itself: {', '.join(generated)})" if generated else ""
        problems = bool(missing_pg or extra_pg)
        report.add(f"  {name:<20} Oracle {len(oracle[name]):>2}, PostgreSQL {len(columns[name]):>2}  "
                   f"{'DIFFERENT' if problems else 'match'}{note}")
        if missing_pg:
            report.block(f"{name}: missing in PostgreSQL: {', '.join(missing_pg)}", "add the columns (schema scripts) before copying")
        for column in extra_pg:
            info = columns[name][column]
            if info["nullable"] or info["default"] is not None:
                report.warn(f"{name}.{column} exists only in PostgreSQL", "it keeps its default / stays empty")
            else:
                report.block(f"{name}.{column} exists only in PostgreSQL and needs a value", "decide the value before copying")
        _pg_stricter(report, name, oracle[name], columns[name])
    report.facts["pg_columns"] = columns
    return columns


def _pg_stricter(report: Report, name: str, oracle: dict, postgres: dict) -> None:
    """A PostgreSQL column that refuses what Oracle allowed: NOT NULL over empty values, or a shorter text."""
    for column in sorted(set(oracle) & set(postgres)):
        source, target = oracle[column], postgres[column]
        if source["nullable"] and not target["nullable"]:
            empty = _count_oracle_nulls(name, column)
            if empty:
                report.block(f"{name}.{column}: {empty} empty value(s) in Oracle but NOT NULL in PostgreSQL",
                             f"give {name}.{column} a value while copying")
        if target["chars"] and source["chars"] and target["chars"] < source["chars"]:
            report.warn(f"{name}.{column}: shorter in PostgreSQL ({target['chars']} < {source['chars']})",
                        "check the longest value before copying")


def _count_oracle_nulls(name: str, column: str) -> int:
    from backend.storage.oracle.connection import get_connection
    with get_connection() as conn:
        with conn.cursor() as cur:
            return int(_one(cur, f"SELECT COUNT(*) FROM {_names()[name]} WHERE {column} IS NULL"))


def _pg_counts(report: Report, cur, columns) -> None:
    report.add("Rows in PostgreSQL (must be empty for \"run\"):")
    counts = {}
    for name, _, _ in TABLES:
        if name in columns:
            counts[name] = int(_one(cur, f"SELECT COUNT(*) FROM public.{name}"))
            report.add(f"  {name:<20} {counts[name]}")
    report.facts["pg_counts"] = counts
    for name, count in counts.items():
        if count:
            report.block(f"the PostgreSQL table {name} already has {count} row(s)",
                         "\"run\" must refuse, unless it is started with --reset (which empties the PostgreSQL tables)")


def _pg_urdu(report: Report, cur) -> None:
    text = _one(cur, "SELECT to_tsvector('simple', 'safety قواعد rules')::text")
    words = {part.split(":")[0].strip("'") for part in text.split()}
    ok = {"safety", "قواعد", "rules"} <= words
    report.facts["urdu_words"] = len(words)
    report.add(f"Urdu locale test: to_tsvector keeps {len(words)} word(s): {'OK' if ok else 'FAILED'}")
    if not ok:
        report.block("Urdu words are lost in to_tsvector (the database locale does not know them)",
                     "recreate the database with a Unicode (ICU) locale: see backend/sql/postgres/README.md")


def _pg_identity(report: Report, columns) -> None:
    report.add("Identity columns (GENERATED ALWAYS AS IDENTITY):")
    wrong = []
    for name, _, key in TABLES:
        if name not in columns:
            continue
        info = columns[name].get(key)
        ok = bool(info and info["identity"] and info["generation"] == "ALWAYS")
        report.add(f"  {name + '.' + key:<34} {'yes' if ok else 'NO'}")
        if not ok:
            wrong.append(f"{name}.{key}")
    report.facts["identity_wrong"] = wrong
    if wrong:
        report.block(f"not GENERATED ALWAYS AS IDENTITY: {', '.join(wrong)}", "apply the schema scripts to an empty database")


def _pg_indexes(report: Report, cur) -> None:
    indexes = {name: definition for name, definition in _select(
        cur, "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'")}
    for name, method in (("idx_chunks_embedding", "hnsw"), ("idx_chunks_tsv", "gin")):
        ok = f"using {method}" in indexes.get(name, "").lower()
        report.add(f"Index {name} ({method}): {'present' if ok else 'MISSING'}")
        if not ok:
            report.block(f"the index {name} ({method}) is missing", "run backend/sql/postgres/03_documents.sql")


def _pg_foreign_keys(report: Report, cur) -> None:
    rows = _select(cur, "SELECT c.conrelid::regclass::text, a.attname FROM pg_constraint c JOIN pg_attribute a "
                        "ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey) WHERE c.contype = 'f' "
                        "AND c.connamespace = 'public'::regnamespace")
    actual = {(t, c) for t, c in rows}
    expected = {(child, column) for child, column, _, _ in FOREIGN_KEYS}
    report.facts["pg_foreign_keys"] = len(actual)
    report.add(f"Foreign keys: {len(actual)} found, {len(expected)} expected: {'match' if actual == expected else 'DIFFERENT'}")
    if actual != expected:
        report.warn(f"the foreign keys differ from the ones checked in section A: {sorted(actual ^ expected)}",
                    "update the orphan check before \"run\"")


# ====================================================================== C. archive state

def check_archive_state(report: Report) -> None:
    from backend.features.archives import files
    report.title("C. Archive state")
    report.add("Kept ONLY in files under ARCHIVE_DIR; there is no database table for it (answered from the code).")
    report.add("  features/archives/files.py   : data_path / manifest_path, read_manifest, write_manifest, manifests")
    report.add("  features/archives/service.py : _row derives ready / archived / verified / deleted from the manifest")
    report.add("                                 (archive, verify, delete_from_database write it); ready months come from")
    report.add("                                 month_summary() of the database that is active")
    report.add("  The audit log also holds ARCHIVE_* events (history, not state). \"Remind me later\" is in the browser.")
    manifests = {kind: files.manifests(kind) for kind in files.KINDS}
    report.facts["archive_manifests"] = {k: len(v) for k, v in manifests.items()}
    report.add(f"  ARCHIVE_DIR = {settings.archive_dir}: " + ", ".join(
        f"{len(v)} {k} month(s)" + (f" ({', '.join(m['month'] for m in v)})" if v else "") for k, v in manifests.items()))
    report.add("  => the migration has no archive state to move; keep using the same ARCHIVE_DIR.")


# ====================================================================== D. summary

def run_plan(report: Report) -> list[str]:
    """What "run" must always do, whatever the check found."""
    offset = report.facts.get("server_offset_hours")
    return [
        "copy in foreign-key order: departments, app_users, user_permissions, audit_log, documents, document_chunks, "
        "chat_sessions, chat_messages",
        "keep every id: INSERT ... OVERRIDING SYSTEM VALUE, then set each identity sequence above the highest id",
        "convert 0/1 flags to boolean, JSON text to jsonb, Oracle VECTOR to pgvector; leave chunk_tsv to PostgreSQL",
        "read every time as UTC" + (f", after subtracting {offset:+.2f} h from {', '.join(SERVER_CLOCK_COLUMNS)}" if offset else
                                    " (the server clock is UTC, so no column needs a shift)"),
        "copy in one transaction (or be restartable), and stop the application while copying so nothing changes",
    ]


def summary(report: Report) -> None:
    report.title("D. Summary")
    report.add("READY for \"run\"" if report.ready else "NOT READY")
    for heading, items in (("BLOCKERS", report.blockers), ("WARNINGS", report.warnings)):
        report.add(f"{heading}: {len(items) if items else 'none'}")
        for number, (what, action) in enumerate(items, start=1):
            report.add(f"  {number}. {what}")
            report.add(f"     run step: {action}")
    report.add("What \"run\" must do in any case:")
    for item in run_plan(report):
        report.add(f"  - {item}")


def run_check() -> Report:
    report = Report()
    report.add("Migration check Oracle -> PostgreSQL (read only: nothing is written to either database)")
    report.add(f"Active backend (DB_BACKEND): {settings.db_backend}")
    check_oracle(report)
    check_postgres(report)
    try:
        check_archive_state(report)
    except Exception as exc:
        report.warn(f"the archive folder could not be read: {_error(exc)}", "check ARCHIVE_DIR by hand")
    summary(report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.storage.migrate_oracle_to_postgres",
                                     description="Move the chatbot's data from Oracle to PostgreSQL.")
    parser.add_argument("command", choices=("check", "run", "verify"),
                        help="check: read-only readiness report; run, verify: later steps")
    args = parser.parse_args(argv)
    if args.command != "check":
        print(f"'{args.command}' is not implemented yet. Only 'check' exists (step 4d-1).")
        return 2
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    try:
        report = run_check()
        print(report.text())
        return 0 if report.ready else 1
    finally:
        try:
            from backend.storage.postgres.connection import close_pool
            close_pool()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
