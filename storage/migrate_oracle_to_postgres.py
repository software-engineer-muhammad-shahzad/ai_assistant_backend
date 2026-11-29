"""Migration of the chatbot's data from Oracle to PostgreSQL (same IDs).

    python -m backend.storage.migrate_oracle_to_postgres check            read-only readiness report
    python -m backend.storage.migrate_oracle_to_postgres run [--reset]    copy everything into PostgreSQL
    python -m backend.storage.migrate_oracle_to_postgres verify           read-only comparison of the two databases

All work while DB_BACKEND=oracle.

`check` reads both databases and prints a report; exit code 0 = READY, 1 = something blocks "run".

`run` refuses (exit code 1) when DB_BACKEND is not "oracle", when the backend answers on localhost:8000, when the check
finds a blocker, or when a PostgreSQL table has rows and --reset is not given. It copies the 8 tables in ONE PostgreSQL
transaction (everything or nothing), keeps every id, and commits only if Oracle did not change meanwhile and every row
arrived. --reset empties the 8 PostgreSQL tables inside that same transaction. Each identity then restarts at the larger
of Oracle's next value and the highest copied id + 1, so an id that Oracle already gave out is never used again.

`verify` compares every row and column (after the known conversions), the identities, the search indexes and the answers
of both storage backends to the same queries; exit code 0 = identical, 1 = differences. It prints ids and column names,
never values.

Oracle is only READ: every statement sent to it goes through _query(), which accepts only SELECT and SHOW. `check` and
`verify` read PostgreSQL the same way (verify also calls the read methods of both storage backends). No password or secret is printed (error texts are scrubbed), and no row content is shown: only
counts, ids and times.

The Oracle table names come from backend/storage/oracle/tables.py at the time of the call (the tests point them at their
scratch tables); PostgreSQL is reached with the PG_* settings through backend/storage/postgres/connection.py.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from array import array
from dataclasses import dataclass, field
from datetime import datetime, timedelta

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

APP_HEALTH_URL = "http://localhost:8000/api/health"
APP_CHECK_SECONDS = 3
BATCH = 500                     # rows read from Oracle and inserted at a time
# the order of the copy (parents before children)
COPY_ORDER = ("departments", "app_users", "user_permissions", "audit_log", "chat_sessions", "chat_messages",
              "documents", "document_chunks")
# the columns that are copied (chunk_tsv is filled by PostgreSQL itself)
COPY_COLUMNS = {
    "departments": ("department_id", "name", "is_active"),
    "app_users": ("user_id", "username", "first_name", "last_name", "employee_no", "department_id", "designation",
                  "password_hash", "role", "is_active", "must_change_password", "password_changed_at", "failed_attempts",
                  "locked_until", "account_expires_at", "created_by", "created_at", "updated_at", "last_login_at", "notes"),
    "user_permissions": ("grant_id", "user_id", "permission", "granted_by", "granted_at", "valid_from", "valid_until",
                         "reason", "revoked_at", "revoked_by"),
    "audit_log": ("audit_id", "event_time", "user_id", "username", "user_role", "action", "target_type", "target_id",
                  "success", "details", "ip_address", "user_agent"),
    "chat_sessions": ("session_id", "user_id", "title", "created_at", "updated_at", "is_deleted", "attached_file_name",
                      "search_in"),
    "chat_messages": ("message_id", "session_id", "role", "content", "search_query", "used_sources", "other_sources",
                      "followups", "answer_found", "model", "created_at", "scope", "scope_file_name", "search_in"),
    "documents": ("doc_id", "file_name", "file_path", "file_type", "file_hash", "source_type", "owner_user", "status",
                  "error_message", "page_count", "chunk_count", "uploaded_at", "indexed_at", "expires_at", "origin",
                  "chat_session_id"),
    "document_chunks": ("chunk_id", "doc_id", "chunk_index", "page_number", "chunk_text", "embedding", "created_at"),
}
BOOLEAN_COLUMNS = {"departments.is_active", "app_users.is_active", "app_users.must_change_password", "audit_log.success",
                   "chat_sessions.is_deleted", "chat_messages.answer_found"}
VECTOR_COLUMN = "document_chunks.embedding"
REBUILT_INDEXES = ("idx_chunks_embedding", "idx_chunks_tsv")      # dropped before the chunks are copied, then recreated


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
        raise RuntimeError("this statement is not a query: the migration may only read here")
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


def _server_offset(cur) -> float:
    """Hours between the Oracle server clock, as SYSTIMESTAMP puts it into a TIMESTAMP column, and UTC."""
    hours = _hours(_one(cur, "SELECT CAST(SYSTIMESTAMP AS TIMESTAMP) - SYS_EXTRACT_UTC(SYSTIMESTAMP) FROM dual"))
    return round(hours * 4) / 4                                     # time zones are multiples of 15 minutes


def _time_zones(report: Report, cur, columns) -> None:
    database_zone, session_zone = _select(cur, "SELECT DBTIMEZONE, SESSIONTIMEZONE FROM dual")[0]
    as_asked = _hours(_one(cur, "SELECT SYSTIMESTAMP - SYS_EXTRACT_UTC(SYSTIMESTAMP) FROM dual"))
    stored = _server_offset(cur)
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
    report.facts["row_blockers"] = []                   # the only blockers that "run --reset" may pass
    for name, count in counts.items():
        if count:
            what = f"the PostgreSQL table {name} already has {count} row(s)"
            report.facts["row_blockers"].append(what)
            report.block(what, "\"run\" refuses, unless it is started with --reset (which empties the PostgreSQL tables)")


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
        "copy in foreign-key order: " + ", ".join(COPY_ORDER),
        "keep every id: INSERT ... OVERRIDING SYSTEM VALUE, then restart each identity at the larger of Oracle's next "
        "value and the highest id + 1",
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


# ====================================================================== run

class MigrationAborted(Exception):
    """A reason to stop "run": the open PostgreSQL transaction is rolled back."""


def backend_is_running() -> bool:
    """True when something answers GET /api/health on this computer (any status, or a connection that stays silent)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(APP_HEALTH_URL, timeout=APP_CHECK_SECONDS):
            return True
    except urllib.error.HTTPError:
        return True
    except urllib.error.URLError:           # nothing is listening (refused, or no connection in time)
        return False
    except OSError:                         # connected, but no proper answer
        return True


def _without_nul(value, counter: list[int]):
    """The value (text, or parsed JSON) without NUL characters; counter[0] counts the removed characters."""
    if isinstance(value, str):
        if "\x00" in value:
            counter[0] += value.count("\x00")
            return value.replace("\x00", "")
        return value
    if isinstance(value, dict):
        return {_without_nul(k, counter): _without_nul(v, counter) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_nul(v, counter) for v in value]
    return value


def _converter(table: str, column: str, offset: timedelta, counter: list[int]):
    """The function that turns one Oracle value into the PostgreSQL value. None (NULL) always stays None."""
    from psycopg.types.json import Jsonb

    from backend.storage.postgres.documents import vector_of

    label = f"{table}.{column}"
    if label in BOOLEAN_COLUMNS:
        def convert(value):
            if value not in (0, 1):
                raise MigrationAborted(f"{label}: a flag that is neither 0 nor 1")
            return bool(value)
    elif (table, column) in JSON_COLUMNS:
        def convert(value):
            value = _text(value)
            if isinstance(value, str):
                value = json.loads(value)
            return Jsonb(_without_nul(value, counter))
    elif label == VECTOR_COLUMN:
        convert = vector_of
    else:
        def convert(value):
            value = _text(value)
            if isinstance(value, str):
                return _without_nul(value, counter)
            if isinstance(value, datetime):
                return value - offset if label in SERVER_CLOCK_COLUMNS else value
            if isinstance(value, int):
                return value
            number = int(value)
            if number != value:
                raise MigrationAborted(f"{label}: a number that is not a whole number")
            return number
    return lambda value: None if value is None else convert(value)


def _oracle_state(cur) -> dict[str, tuple]:
    """{table: (rows, highest id)} in Oracle, now."""
    state = {}
    for name, _, key in TABLES:
        count, highest = _select(cur, f"SELECT COUNT(*), MAX({key}) FROM {_names()[name]}")[0]
        state[name] = (int(count), None if highest is None else int(highest))
    return state


def _oracle_next(cur) -> dict[str, int]:
    """{table: the next value of the identity sequence in Oracle}. LAST_NUMBER can be ahead of what was really used
    (sequence cache): ahead is safe."""
    found = {}
    for name, _, key in TABLES:
        rows = _select(cur, "SELECT s.last_number FROM user_tab_identity_cols c JOIN user_sequences s "
                            "ON s.sequence_name = c.sequence_name WHERE c.table_name = :t AND c.column_name = :c",
                       {"t": _names()[name].upper(), "c": key.upper()})
        if not rows:
            raise MigrationAborted(f"no identity sequence found in Oracle for {name}.{key}")
        found[name] = int(rows[0][0])
    return found


def identity_value(oracle_next: int, highest_id: int | None) -> int:
    """The value an identity must restart at: no id that either database gave out is used again."""
    return max(oracle_next, (highest_id or 0) + 1)


def _copy_table(source, target, table: str, offset: timedelta, counter: list[int]) -> tuple[int, int]:
    """Copy one table. Returns (rows read, rows inserted)."""
    columns = COPY_COLUMNS[table]
    key = columns[0]
    converters = [_converter(table, column, offset, counter) for column in columns]
    # TO_CLOB: the stored JSON text (the driver would otherwise decode a column with an IS JSON check itself)
    selected = ", ".join(f"TO_CLOB({c}) AS {c}" if (table, c) in JSON_COLUMNS else c for c in columns)
    insert = (f"INSERT INTO public.{table} ({', '.join(columns)}) OVERRIDING SYSTEM VALUE "
              f"VALUES ({', '.join(['%s'] * len(columns))})")
    source.arraysize = BATCH
    _query(source, f"SELECT {selected} FROM {_names()[table]} ORDER BY {key}")
    read = inserted = 0
    while rows := source.fetchmany(BATCH):
        converted = [tuple(convert(value) for convert, value in zip(converters, row)) for row in rows]
        target.executemany(insert, converted)
        read += len(rows)
        inserted += target.rowcount
    return read, inserted


def _copy_everything(report: Report, reset: bool, offset: timedelta) -> dict:
    """The whole copy in one PostgreSQL transaction. Raises (and so rolls back) on any problem."""
    from backend.storage.oracle.connection import get_connection
    from backend.storage.postgres.connection import transaction

    result: dict = {"tables": {}, "identities": {}}
    step = "connecting"
    try:
        with get_connection() as oracle, transaction() as pg:
            source, target = oracle.cursor(), pg.cursor()
            step = "reading the Oracle row counts"
            before = _oracle_state(source)
            every_table = ", ".join(f"public.{name}" for name in COPY_ORDER)
            if reset:
                step = "emptying the PostgreSQL tables (--reset)"
                target.execute(f"TRUNCATE {every_table} RESTART IDENTITY CASCADE")
            else:
                for name in COPY_ORDER:
                    if _one(target, f"SELECT COUNT(*) FROM public.{name}"):
                        raise MigrationAborted(f"the PostgreSQL table {name} has rows (use --reset to replace them)")

            definitions: list[str] = []
            for table in COPY_ORDER:
                if table == "document_chunks":
                    step = "dropping the search indexes"
                    found = dict(_select(target, "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' "
                                                 "AND tablename = 'document_chunks'"))
                    definitions = [found[name] for name in REBUILT_INDEXES]
                    for name in REBUILT_INDEXES:
                        target.execute(f"DROP INDEX public.{name}")
                step = f"copying {table}"
                counter = [0]
                read, inserted = _copy_table(source, target, table, offset, counter)
                result["tables"][table] = {"read": read, "inserted": inserted, "nul": counter[0]}
            step = "recreating the search indexes"
            for definition in definitions:
                target.execute(definition)

            step = "reading the Oracle identity sequences"
            oracle_next = _oracle_next(source)
            for name, _, key in TABLES:
                step = f"restarting the identity of {name}"
                highest = _one(target, f"SELECT MAX({key}) FROM public.{name}")
                restart = identity_value(oracle_next[name], highest)
                target.execute(f"ALTER TABLE public.{name} ALTER COLUMN {key} RESTART WITH {int(restart)}")
                result["identities"][name] = (oracle_next[name], (highest or 0) + 1, restart)

            step = "checking the result"
            after = _oracle_state(source)
            for name in COPY_ORDER:
                if after[name] != before[name]:
                    raise MigrationAborted(f"the Oracle table {name} changed during the copy (rows, highest id: "
                                           f"{before[name]} -> {after[name]})")
                count = int(_one(target, f"SELECT COUNT(*) FROM public.{name}"))
                if count != after[name][0]:
                    raise MigrationAborted(f"{name}: PostgreSQL has {count} rows, Oracle has {after[name][0]}")
                result["tables"][name]["postgres"] = count
            step = "committing"
    except MigrationAborted as exc:
        result["reason"] = _scrub(str(exc))
    except Exception as exc:
        result["reason"] = f"error while {step}: {_error(exc)}"
    return result


def _analyze() -> None:
    from backend.storage.postgres.connection import transaction

    with transaction() as conn:
        for name in COPY_ORDER:
            conn.execute(f"ANALYZE public.{name}")


def run_migration(reset: bool = False, skip_app_check: bool = False, clock_offset_hours: float | None = None,
                  out=print) -> int:
    """The "run" command. Returns the exit code: 0 = committed, 1 = refused or rolled back."""
    started = time.monotonic()
    out(f"Migration run Oracle -> PostgreSQL ({settings.pg_host}:{settings.pg_port}, database {settings.pg_database})"
        + ("  --reset" if reset else ""))

    def refuse(reason: str) -> int:
        out(f"REFUSED: {reason}")
        out("Nothing was changed.")
        return 1

    if settings.db_backend != "oracle":
        return refuse(f"DB_BACKEND is \"{settings.db_backend}\". The copy only runs while the application uses Oracle "
                      "(DB_BACKEND=oracle); otherwise it could overwrite newer PostgreSQL data.")
    if skip_app_check:
        out("Backend check skipped (--skip-app-check).")
    elif backend_is_running():
        return refuse(f"the backend is running ({APP_HEALTH_URL} answers). Stop it (Ctrl+C in the uvicorn window), "
                      "so that nothing changes during the copy, and start \"run\" again.")
    else:
        out(f"Backend check: nothing answers on {APP_HEALTH_URL}.")

    report = run_check()
    allowed = set(report.facts.get("row_blockers", [])) if reset else set()
    blocking = [what for what, _ in report.blockers if what not in allowed]
    summary_at = next(i for i, line in enumerate(report.lines) if line == "D. Summary")
    out("")
    out("Check made by \"run\":")
    out("\n".join(report.lines[summary_at - 1:]))
    out("")
    if blocking:
        rows_only = set(blocking) <= set(report.facts.get("row_blockers", []))
        return refuse(("PostgreSQL already has rows. Use --reset to replace them. " if rows_only else
                       "the check found a blocker. ") + "; ".join(blocking))
    if report.facts["oracle_columns"] and any(
            set(COPY_COLUMNS[name]) != set(report.facts["oracle_columns"][name]) for name in COPY_ORDER):
        wrong = [name for name in COPY_ORDER if set(COPY_COLUMNS[name]) != set(report.facts["oracle_columns"][name])]
        return refuse(f"the columns of {', '.join(wrong)} differ from the list this program copies; update it first")

    measured = report.facts["server_offset_hours"]
    hours = measured if clock_offset_hours is None else clock_offset_hours
    out(f"Clock offset: {hours:+.2f} h is subtracted from {', '.join(SERVER_CLOCK_COLUMNS)} "
        + (f"(--clock-offset-hours; the check measured {measured:+.2f} h)." if clock_offset_hours is not None else
           "(measured by the check).") + " All other times are copied unchanged.")

    result = _copy_everything(report, reset, timedelta(hours=hours))
    committed = "reason" not in result
    out("")
    out(f"  {'table':<20}{'read':>8}{'inserted':>10}{'NULs removed':>14}")
    for name in COPY_ORDER:
        row = result["tables"].get(name)
        out(f"  {name:<20}" + (f"{row['read']:>8}{row['inserted']:>10}{row['nul']:>14}" if row else "       - (not reached)"))
    if result["identities"]:
        out("Identity restart values (the next new id):")
        out(f"  {'table':<20}{'Oracle next':>13}{'highest id + 1':>16}{'used':>8}")
        for name, (oracle_value, own_value, used) in result["identities"].items():
            out(f"  {name:<20}{oracle_value:>13}{own_value:>16}{used:>8}")
    if committed:
        out("Checked before the commit: Oracle unchanged during the copy, and every PostgreSQL count equals Oracle's.")
        try:
            _analyze()
            out("ANALYZE done for the 8 tables.")
        except Exception as exc:
            out(f"WARNING: the data is committed, but ANALYZE failed: {_error(exc)}")
    out(f"Total time: {time.monotonic() - started:.1f} s")
    out("COMMITTED" if committed else f"ROLLED BACK: {result['reason']}  (PostgreSQL is as it was before)")
    return 0 if committed else 1


# ====================================================================== verify (read only)

MAX_LISTED = 10                         # differences listed per table / per query


def _expected(table: str, column: str, value, offset: timedelta):
    """What PostgreSQL should hold for one Oracle value. Written separately from the converters of "run" on purpose."""
    value = _text(value)
    if value is None:
        return None
    label = f"{table}.{column}"
    if label in BOOLEAN_COLUMNS:
        return bool(value) if value in (0, 1) else value
    if (table, column) in JSON_COLUMNS:
        return _without_nul(json.loads(value) if isinstance(value, str) else value, [0])
    if label == VECTOR_COLUMN:
        return array("f", value)
    if isinstance(value, str):
        return _without_nul(value, [0])
    if isinstance(value, datetime) and label in SERVER_CLOCK_COLUMNS:
        return value - offset
    return value


def _actual(table: str, column: str, value):
    if value is not None and f"{table}.{column}" == VECTOR_COLUMN:
        return array("f", value.to_list() if hasattr(value, "to_list") else value)
    return value


def _differences(expected, actual, path: str = "") -> list[str]:
    """The places where two values differ (names only, no values). True is not 1, and vectors are compared as float32."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        found = [f"{path}.{k}".lstrip(".") + " (only on one side)" for k in sorted(set(expected) ^ set(actual), key=str)]
        for key in expected:
            if key in actual:
                found += _differences(expected[key], actual[key], f"{path}.{key}".lstrip("."))
        return found
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return [f"{path or 'list'} (length {len(expected)} / {len(actual)})"]
        return [d for i, (a, b) in enumerate(zip(expected, actual)) for d in _differences(a, b, f"{path}[{i}]")]
    if isinstance(expected, array) or isinstance(actual, array):
        same = isinstance(expected, array) and isinstance(actual, array) and expected.tobytes() == actual.tobytes()
    elif isinstance(expected, bool) or isinstance(actual, bool):
        same = type(expected) is type(actual) and expected == actual
    else:
        same = expected == actual
    return [] if same else [path or "value"]


def _rows(cur, sql: str):
    _query(cur, sql)
    while rows := cur.fetchmany(BATCH):
        yield from rows


def _compare_table(source, pg, table: str, offset: timedelta) -> dict:
    """Walk both tables in id order. Returns the counts and the first MAX_LISTED differences."""
    columns = COPY_COLUMNS[table]
    key = columns[0]
    selected = ", ".join(f"TO_CLOB({c}) AS {c}" if (table, c) in JSON_COLUMNS else c for c in columns)
    result = {"oracle": 0, "postgres": 0, "missing": 0, "extra": 0, "values": 0, "listed": []}

    def note(text: str) -> None:
        if len(result["listed"]) < MAX_LISTED:
            result["listed"].append(text)

    with pg.cursor(name=f"verify_{table}") as target:       # a server-side cursor: the rows are streamed
        source.arraysize = target.itersize = BATCH
        left = _rows(source, f"SELECT {selected} FROM {_names()[table]} ORDER BY {key}")
        right = _rows(target, f"SELECT {', '.join(columns)} FROM public.{table} ORDER BY {key}")
        a, b = next(left, None), next(right, None)
        while a is not None or b is not None:
            if b is None or (a is not None and a[0] < b[0]):
                result["oracle"] += 1
                result["missing"] += 1
                note(f"{key} {int(a[0])}: missing in PostgreSQL")
                a = next(left, None)
            elif a is None or b[0] < a[0]:
                result["postgres"] += 1
                result["extra"] += 1
                note(f"{key} {b[0]}: only in PostgreSQL")
                b = next(right, None)
            else:
                result["oracle"] += 1
                result["postgres"] += 1
                for column, value, other in zip(columns, a, b):
                    try:
                        different = _differences(_expected(table, column, value, offset), _actual(table, column, other))
                    except (ValueError, TypeError):
                        different = ["the Oracle value cannot be converted"]
                    if different:
                        result["values"] += 1
                        note(f"{key} {b[0]}: {column} differs")
                a, b = next(left, None), next(right, None)
    return result


def _storage_answers(offset: timedelta) -> list[tuple[str, int, list[str]]]:
    """The same read queries through both storage backends: [(query, answers compared, differences)]."""
    from backend.core.timeutil import utcnow
    from backend.storage.oracle.audit import OracleAuditStore
    from backend.storage.oracle.chats import OracleChatStore
    from backend.storage.oracle.chunks import OracleChunkSearch
    from backend.storage.oracle.connection import get_connection
    from backend.storage.oracle.departments import OracleDepartmentStore
    from backend.storage.oracle.documents import OracleDocumentStore
    from backend.storage.oracle.users import OracleUserStore
    from backend.storage.postgres.audit import PostgresAuditStore
    from backend.storage.postgres.chats import PostgresChatStore
    from backend.storage.postgres.chunks import PostgresChunkSearch
    from backend.storage.postgres.departments import PostgresDepartmentStore
    from backend.storage.postgres.documents import PostgresDocumentStore
    from backend.storage.postgres.users import PostgresUserStore

    with get_connection() as conn:
        with conn.cursor() as cur:
            users = [(int(i), n) for i, n in _select(cur, f"SELECT user_id, username FROM {_names()['app_users']} "
                                                          "ORDER BY user_id")]
            chunks = _select(cur, f"SELECT c.chunk_id, d.owner_user FROM {_names()['document_chunks']} c "
                                  f"JOIN {_names()['documents']} d ON d.doc_id = c.doc_id WHERE d.status = 'READY' "
                                  "AND (d.expires_at IS NULL OR d.expires_at > :now) ORDER BY c.chunk_id",
                             {"now": utcnow()})
            queries = []
            if chunks:                                          # the first, a middle and the last searchable chunk
                for chunk_id, owner in [chunks[i] for i in sorted({0, len(chunks) // 2, len(chunks) - 1})]:
                    _query(cur, f"SELECT embedding FROM {_names()['document_chunks']} WHERE chunk_id = :c", {"c": chunk_id})
                    queries.append((int(chunk_id), owner or (users[0][1] if users else None),
                                    array("f", cur.fetchone()[0])))

    now = utcnow()
    results: list[tuple[str, int, list[str]]] = []

    def compare(name: str, pairs: list[tuple[str, object, object]]) -> None:
        found = []
        for label, oracle_answer, postgres_answer in pairs:
            found += [f"{label}{': ' if label else ''}{place} differs"
                      for place in _differences(_without_nul(_listed(oracle_answer), [0]), _listed(postgres_answer))]
        results.append((name, len(pairs), found))

    oracle, postgres = OracleUserStore(), PostgresUserStore()
    compare("users.find_by_id", [(f"user_id {i}", oracle.find_by_id(i), postgres.find_by_id(i)) for i, _ in users])
    compare("users.list_page (page 1)", [("", oracle.list_page(None, None, None, None, now, 1, 50),
                                          postgres.list_page(None, None, None, None, now, 1, 50))])
    compare("departments.list_all", [("", OracleDepartmentStore().list_all(), PostgresDepartmentStore().list_all())])

    oracle, postgres = OracleChatStore(), PostgresChatStore()
    sessions, messages = [], []
    for user_id, _ in users:
        mine = oracle.list_sessions(user_id, 1, 100000)
        sessions.append((f"user_id {user_id}", mine, postgres.list_sessions(user_id, 1, 100000)))
        for session in mine[0]:
            sid = session["session_id"]
            messages.append((f"session_id {sid}", oracle.messages(sid), postgres.messages(sid)))
    compare("chats.list_sessions (every user)", sessions)
    compare("chats.messages (their chats)", messages)

    filters = {"user": None, "department_id": None, "action": None, "date_from": None, "date_to": None, "success": None}
    compare("audit.query (page 1)", [("", _parsed_details(OracleAuditStore().query(1, 50, dict(filters))),
                                      _parsed_details(PostgresAuditStore().query(1, 50, dict(filters))))])

    oracle, postgres = OracleDocumentStore(), PostgresDocumentStore()
    visible = []
    for user_id, username in users:
        theirs = [dict(d) for d in oracle.list_visible(username, None)]
        for document in theirs:
            for column in ("uploaded_at", "indexed_at"):        # the server-clock columns, as the copy shifts them
                if document.get(column) is not None:
                    document[column] -= offset
        visible.append((f"user_id {user_id}", theirs, postgres.list_visible(username, None)))
    compare("documents.list_visible (every user)", visible)

    oracle, postgres = OracleChunkSearch(), PostgresChunkSearch()
    found: list[str] = []
    for chunk_id, owner, vector in queries:
        a = oracle.vector_search(vector, 5, owner)
        b = postgres.vector_search(vector, 5, owner)
        first = {h["chunk_id"]: h["similarity"] for h in a}
        second = {h["chunk_id"]: h["similarity"] for h in b}
        label = f"query = embedding of chunk_id {chunk_id}"
        if set(first) != set(second):
            found.append(f"{label}: different chunk ids {sorted(first)} / {sorted(second)}")
            continue
        found += [f"{label}: similarity of chunk_id {i} differs by more than 0.001"
                  for i in first if abs(first[i] - second[i]) > 0.001 + 1e-9]
        # equally similar chunks may come in either order; any other order difference counts
        if any(abs(x["similarity"] - y["similarity"]) > 0.001 + 1e-9 for x, y in zip(a, b)):
            found.append(f"{label}: the order differs")
    results.append(("chunks.vector_search (stored embeddings)", len(queries), found))
    return results


def _parsed_details(answer: tuple[list[dict], int]) -> tuple[list[dict], int]:
    """audit.query: Oracle hands `details` over as JSON text, PostgreSQL as parsed JSON (the application accepts both)."""
    rows, total = answer
    return [{**r, "details": json.loads(r["details"]) if isinstance(r["details"], str) else r["details"]}
            for r in rows], total


def _listed(value):
    """Tuples as lists, so that answers of both backends are compared item by item."""
    return [_listed(v) for v in value] if isinstance(value, tuple) else value


def run_verify(clock_offset_hours: float | None = None, out=print) -> int:
    """The "verify" command. Returns 0 when the two databases are identical, else 1."""
    from backend.storage.oracle.connection import get_connection
    from backend.storage.postgres.connection import transaction

    out("Migration verify: Oracle (source) compared with PostgreSQL (target). Read only.")
    out(f"PostgreSQL {settings.pg_host}:{settings.pg_port}, database {settings.pg_database}; "
        f"active backend (DB_BACKEND): {settings.db_backend}")
    total = 0
    step = "connecting"
    try:
        with get_connection() as oracle, transaction() as pg:
            source, target = oracle.cursor(), pg.cursor()
            measured = _server_offset(source)
            hours = measured if clock_offset_hours is None else clock_offset_hours
            offset = timedelta(hours=hours)
            out(f"Clock offset used for {', '.join(SERVER_CLOCK_COLUMNS)}: {hours:+.2f} h"
                + ("" if clock_offset_hours is None else f" (--clock-offset-hours; measured {measured:+.2f} h)"))

            out("")
            out("1. Rows and values")
            out(f"  {'table':<20}{'Oracle':>8}{'PostgreSQL':>12}{'missing':>9}{'extra':>7}{'values differ':>15}")
            for table in COPY_ORDER:
                step = f"comparing {table}"
                r = _compare_table(source, pg, table, offset)
                count = r["missing"] + r["extra"] + r["values"]
                total += count
                out(f"  {table:<20}{r['oracle']:>8}{r['postgres']:>12}{r['missing']:>9}{r['extra']:>7}{r['values']:>15}")
                for line in r["listed"]:
                    out(f"      {line}")
                if count > len(r["listed"]):
                    out(f"      ... and {count - len(r['listed'])} more")

            out("")
            out("2. Identities (the next new id in PostgreSQL must not be below the required value)")
            out(f"  {'table':<20}{'Oracle next':>13}{'highest id + 1':>16}{'required':>10}{'PostgreSQL next':>17}")
            step = "reading the identities"
            oracle_next = _oracle_next(source)
            for name, _, key in TABLES:
                highest = max(_one(source, f"SELECT NVL(MAX({key}), 0) FROM {_names()[name]}"),
                              _one(target, f"SELECT COALESCE(MAX({key}), 0) FROM public.{name}"))
                required = identity_value(oracle_next[name], int(highest))
                sequence = _one(target, "SELECT pg_get_serial_sequence(%s, %s)", (f"public.{name}", key))
                last, called = _select(target, f"SELECT last_value, is_called FROM {sequence}")[0]
                following = int(last) + (1 if called else 0)
                ok = following >= required
                total += 0 if ok else 1
                out(f"  {name:<20}{oracle_next[name]:>13}{int(highest) + 1:>16}{required:>10}{following:>17}"
                    + ("" if ok else "   TOO LOW"))

            out("")
            out("3. Search indexes (PostgreSQL)")
            step = "checking the indexes"
            indexes = {n for (n,) in _select(target, "SELECT indexname FROM pg_indexes WHERE schemaname = 'public' "
                                                     "AND tablename = 'document_chunks'")}
            for name in REBUILT_INDEXES:
                total += 0 if name in indexes else 1
                out(f"  {name}: {'present' if name in indexes else 'MISSING'}")
            empty = int(_one(target, "SELECT COUNT(*) FROM public.document_chunks WHERE chunk_tsv IS NULL "
                                     "OR (chunk_tsv = ''::tsvector AND chunk_text ~ '[[:alnum:]]')"))
            total += 1 if empty else 0
            out(f"  chunks without a filled chunk_tsv: {empty}")

        out("")
        out("4. The same queries through both storage backends")
        step = "running the storage queries"
        for name, compared, found in _storage_answers(offset):
            total += len(found)
            out(f"  {name:<42} compared {compared:>4}    {'same' if not found else f'{len(found)} difference(s)'}")
            for line in found[:MAX_LISTED]:
                out(f"      {line}")
            if len(found) > MAX_LISTED:
                out(f"      ... and {len(found) - MAX_LISTED} more")
    except Exception as exc:
        out("")
        out(f"VERIFY FAILED while {step}: {_error(exc)}")
        return 1
    out("")
    out("RESULT: IDENTICAL" if total == 0 else f"RESULT: {total} DIFFERENCE(S)")
    return 0 if total == 0 else 1


# ====================================================================== command line

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.storage.migrate_oracle_to_postgres",
                                     description="Move the chatbot's data from Oracle to PostgreSQL.")
    parser.add_argument("command", choices=("check", "run", "verify"),
                        help="check: read-only readiness report; run: copy the data; verify: compare both databases")
    parser.add_argument("--reset", action="store_true", help="run: empty the PostgreSQL tables first (same transaction)")
    parser.add_argument("--skip-app-check", action="store_true", help="run: do not check that the backend is stopped (tests)")
    parser.add_argument("--clock-offset-hours", type=float, metavar="N",
                        help="run, verify: the shift of the 3 Oracle server-clock columns, instead of the measured offset")
    args = parser.parse_args(argv)
    if args.command != "run" and (args.reset or args.skip_app_check):
        parser.error("--reset and --skip-app-check belong to \"run\"")
    if args.command == "check" and args.clock_offset_hours is not None:
        parser.error("--clock-offset-hours belongs to \"run\" and \"verify\"")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    try:
        if args.command == "run":
            return run_migration(args.reset, args.skip_app_check, args.clock_offset_hours,
                                 out=lambda line: print(line, flush=True))
        if args.command == "verify":
            return run_verify(args.clock_offset_hours, out=lambda line: print(line, flush=True))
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
