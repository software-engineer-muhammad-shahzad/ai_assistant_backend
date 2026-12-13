"""The interface between the chatbot and its own database.

EVERY SQL statement for the chatbot's data lives in the storage layer (backend/storage/postgres/).
The rest of the backend only calls the classes below.

Rules for a backend:
  * Methods take and return plain Python values: dict, list, tuple, str, int, bool, datetime.
    No cursor, row or connection ever leaves the backend.
  * All times are naive UTC datetimes (what the application already uses).
  * Every method opens and closes its own connection and commits its own changes.
  * A vector is an array.array("f") of 1024 floats (the output of backend/core/embeddings.py).

This is NOT used for the records database (read-only, a later phase): it will have its own code (features/chat/records.py).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator


# ------------------------------------------------------------------ documents

@dataclass
class IngestStart:
    """Result of DocumentStore.begin_ingest()."""
    skipped: bool          # the same file (same hash) is already READY: nothing to do
    doc_id: int | None     # the new PROCESSING row (None when skipped)


@dataclass
class DeletedDocument:
    """Result of DocumentStore.delete_knowledge()."""
    file_path: str
    source_type: str
    still_used: bool       # another document row points at the same file


class DocumentStore(ABC):
    """The `documents` table and its chunks (saving, listing, deleting)."""

    # ---- ingestion (backend/features/documents/ingestion/pipeline.py, worker.py)
    @abstractmethod
    def mark_pending(self, file_path: str, file_name: str, file_type: str, file_hash: str,
                     source_type: str, owner_user: str | None, expires_at: datetime | None,
                     origin: str = "UPLOADS") -> None:
        """Show a file as PENDING while it waits in the queue. Does nothing if the same file
        (same path, same hash) is already READY; otherwise sets the existing rows to PENDING
        or creates a PENDING row."""

    @abstractmethod
    def begin_ingest(self, file_path: str, file_name: str, file_type: str, file_hash: str,
                     source_type: str, owner_user: str | None, expires_at: datetime | None,
                     force: bool) -> IngestStart:
        """Unless the same file is READY (and not `force`): delete the old rows (their chunks go with
        them) and create a PROCESSING row. Committed before the slow extraction starts."""

    @abstractmethod
    def finish_ingest(self, doc_id: int, page_count: int, chunks: list[tuple[int, str]], vectors: list) -> None:
        """Save all chunks (page_number, text) with their vectors and mark the document READY, in
        ONE commit. chunk_index is the position in `chunks`."""

    @abstractmethod
    def mark_failed(self, doc_id: int, message: str) -> None:
        """Keep the row, show the error (the message is shortened to fit the column)."""

    @abstractmethod
    def unfinished(self) -> list[dict]:
        """PENDING / PROCESSING documents: doc_id, file_path, source_type, owner_user, expires_at."""

    # ---- reading
    @abstractmethod
    def knowledge_exists(self, file_path: str) -> bool: ...

    @abstractmethod
    def user_upload_exists(self, owner_user: str, file_path: str) -> bool: ...

    @abstractmethod
    def file_path_in_use(self, file_path: str) -> bool:
        """Does any document row still point at this file?"""

    @abstractmethod
    def get(self, doc_id: int) -> dict | None:
        """file_path, source_type, owner_user of one document (None: it does not exist)."""

    @abstractmethod
    def get_own(self, doc_id: int, owner_user: str) -> dict | None:
        """doc_id, file_name, file_path, origin of a USER_UPLOAD owned by `owner_user` (None otherwise)."""

    @abstractmethod
    def list_visible_page(self, owner_user: str, source_type: str | None, query: str | None, status: str | None,
                          kind: str | None, page: int, page_size: int) -> tuple[list[dict], int]:
        """One page of the knowledge documents plus the caller's own uploads, newest first (then doc_id), and the
        total. Filters, applied before paging: `query` (part of the file name), `status` ("READY", ...) and `kind`
        (one of FILE_KINDS, or "image" = any other type). Each dict has the LIST_COLUMNS and file_path."""

    @abstractmethod
    def counts_by_status(self, source_type: str, owner_user: str | None, active_limit: int) -> dict:
        """Numbers over ALL documents of this kind (for one owner when given): {"total", "chunks", "failed",
        "active" (PENDING or PROCESSING), "active_names" (at most `active_limit` of their file names)}."""

    @abstractmethod
    def statuses_by_name(self, source_type: str, owner_user: str | None, names: list[str]) -> dict[str, dict]:
        """{file_name: {"status", "error_message"}} of the newest document with each name that exists."""

    @abstractmethod
    def valid_ids(self, doc_ids: list[int], source_type: str, owner_user: str | None, now: datetime) -> set[int]:
        """Which of these ids can be searched: READY, not expired, of this source_type ("KNOWLEDGE" or "USER_UPLOAD")
        and, for uploads, owned by `owner_user`. Anything else (unknown id, another user's file) is simply missing."""

    @abstractmethod
    def names_of(self, doc_ids: list[int]) -> dict[int, str]:
        """{doc_id: file_name}."""

    @abstractmethod
    def list_selectable(self, source_type: str, owner_user: str | None, query: str | None, page: int, page_size: int,
                        now: datetime) -> tuple[list[dict], int]:
        """READY, not expired documents of one kind for the "Search in" panel, A to Z, with an optional name search.
        Each dict: doc_id, file_name, file_type, page_count, origin, expires_at."""

    @abstractmethod
    def find_own_by_name(self, owner_user: str, file_name: str) -> dict | None:
        """The user's own upload with this file name (a name is unique per user: same name = replaced):
        doc_id, file_name, status, error_message, page_count, expires_at. None when there is none."""

    @abstractmethod
    def list_own_page(self, owner_user: str, page: int, page_size: int) -> tuple[list[dict], int]:
        """One page of the user's own uploads, newest first (then doc_id), and the total count (OWN_COLUMNS,
        datetimes as they are)."""

    @abstractmethod
    def inspect_by_path(self, file_path: str) -> tuple[dict | None, int]:
        """(the newest KNOWLEDGE document row for this path or None, its chunk count). For test scripts."""

    # ---- changing
    @abstractmethod
    def set_pending(self, doc_id: int) -> None:
        """Status PENDING and no error message (re-index)."""

    @abstractmethod
    def delete_knowledge(self, doc_id: int) -> DeletedDocument | None:
        """Delete a KNOWLEDGE document (its chunks go with it). None: not found or not a knowledge document."""

    @abstractmethod
    def delete_own(self, doc_id: int, owner_user: str) -> dict | None:
        """Delete one of the user's own uploads. Returns {"file_name", "file_path", "origin"}, or None if it is not theirs."""

    @abstractmethod
    def delete_expired_uploads(self, now: datetime) -> list[dict]:
        """Delete USER_UPLOAD documents whose expires_at has passed (rows, chunks and vectors).
        Returns one dict per document: doc_id, file_name, file_path, owner_user, origin."""

    @abstractmethod
    def set_chat_session(self, owner_user: str, file_name: str, session_id: int) -> None:
        """Remember which chat a chat attachment (origin CHAT) was attached in first. Does nothing for other files
        or when a chat is already recorded."""

    @abstractmethod
    def chat_files_of(self, owner_user: str, user_id: int, session_id: int, attached_name: str | None) -> list[dict]:
        """The chat attachments (origin CHAT) of this chat that are NOT attached to another of the user's chats:
        doc_id, file_name, file_path. These are the files deleted together with the chat."""


OWN_COLUMNS = ("doc_id", "file_name", "file_type", "status", "page_count", "chunk_count",
               "error_message", "uploaded_at", "indexed_at", "expires_at", "origin", "chat_session_id")
LIST_COLUMNS = ("doc_id", "file_name", "file_type", "source_type", "status", "page_count",
                "chunk_count", "error_message", "uploaded_at", "indexed_at")
FILE_KINDS = ("pdf", "docx", "pptx", "xlsx", "csv", "txt")      # every other file type counts as "image"


# ------------------------------------------------------------------ search

class ChunkSearch(ABC):
    """Searching the indexed chunks. Only READY, unexpired documents are searched; knowledge documents
    always, USER_UPLOAD documents only for their owner (`owner_user`)."""

    @abstractmethod
    def vector_search(self, query_vector, top_k: int, owner_user: str | None, scope: dict | None = None) -> list[dict]:
        """The chunks most similar to the question, best first. Each dict: chunk_id, doc_id, file_name,
        page_number, chunk_index, chunk_text, similarity (1 - cosine distance, 3 decimals).

        `scope` is the allowed-document filter of the chat's "Search in" selection:
        {"knowledge": "all" | [doc_ids] | None, "uploads": "all" | [doc_ids] | None}. None as a whole = knowledge (all)
        + the user's own uploads (all). A scope can only make the search smaller: documents the user may not read
        (other users' uploads, documents that are not READY or expired) are never searched."""

    @abstractmethod
    def trigram_search(self, question: str, top_k: int, owner_user: str | None, scope: dict | None = None) -> list[dict]:
        """Typo-tolerant word search, best first: chunk_id, doc_id, file_name, page_number, chunk_index, chunk_text,
        trigram_rank (1 = best). [] when it cannot run."""

    @abstractmethod
    def document_chunks(self, doc_id: int) -> list[dict]:
        """Every chunk of one document in reading order: page_number, chunk_index, chunk_text."""

    @abstractmethod
    def texts(self, chunk_ids: list[int]) -> dict[int, str]:
        """{chunk_id: chunk_text} of the chunks that still exist (saved chats only keep references)."""

    @abstractmethod
    def get_chunk(self, doc_id: int, chunk_index: int, query_vector) -> dict | None:
        """One chunk of a READY document with its similarity to the question (the "neighbour" chunk)."""

    @abstractmethod
    def similarities(self, chunk_ids: list[int], query_vector) -> dict[int, float]:
        """Vector similarity of specific chunks, in one query."""

    @abstractmethod
    def keyword_search(self, question: str, top_k: int, owner_user: str | None, scope: dict | None = None) -> list[dict]:
        """Keyword search, best first. Each dict: chunk_id, doc_id, file_name, page_number, chunk_index,
        chunk_text, keyword_score (0-100), keyword_rank (1 = best). Returns [] when there is nothing to
        search for or the keyword index is missing (the chat then works with the vector search alone)."""

    @abstractmethod
    def keyword_query(self, question: str) -> str | None:
        """The backend's own keyword query for the question (for logs and test scripts), or None."""


# ------------------------------------------------------------------ users, departments, permissions

class UserStore(ABC):
    """The users table. Records are dicts with USER_FIELDS (+ "password_hash"); is_active and
    must_change_password are bool."""

    @abstractmethod
    def find_by_id(self, user_id: int) -> dict | None: ...

    @abstractmethod
    def find_by_username(self, username: str) -> dict | None: ...

    @abstractmethod
    def list_page(self, search: str | None, department_id: int | None, role: str | None,
                  status: str | None, now: datetime, page: int, page_size: int) -> tuple[list[dict], int]:
        """One page of users + the total. Each record also has question_count, upload_count and
        knowledge_permission_until (a datetime or None)."""

    @abstractmethod
    def counts(self, user_id: int, username: str) -> tuple[int, int]:
        """(number of chat questions, number of uploaded documents)."""

    @abstractmethod
    def insert(self, fields: dict, now: datetime) -> int:
        """Create a user; returns the new user_id. Raises DuplicateUser for an existing employee number."""

    @abstractmethod
    def update(self, user_id: int, fields: dict, now: datetime) -> None:
        """Change the given profile fields (a bool is accepted for is_active)."""

    @abstractmethod
    def set_password(self, user_id: int, password_hash: str, must_change: bool, now: datetime) -> None:
        """New password: sessions issued before `now` stop working, failed attempts and lock are cleared."""

    @abstractmethod
    def unlock(self, user_id: int, now: datetime) -> None: ...

    @abstractmethod
    def record_failure(self, user_id: int, max_attempts: int, lock_until: datetime) -> None:
        """Count a failed login; the failure that reaches `max_attempts` locks the account until `lock_until`."""

    @abstractmethod
    def record_success(self, user_id: int, now: datetime) -> None: ...

    @abstractmethod
    def replace_hash(self, user_id: int, password_hash: str) -> None: ...

    @abstractmethod
    def count_other_active_admins(self, exclude_user_id: int, now: datetime) -> int: ...

    @abstractmethod
    def history(self, user_id: int, username: str) -> dict:
        """What ties a user to the rest of the data: {"chats", "uploads", "grants", "audit", "created_users"} (counts).
        "audit" counts events the user did and events done to the user other than the creation."""

    @abstractmethod
    def delete(self, user_id: int) -> bool:
        """Really delete the user row (only for a user with no history; the audit log keeps its rows)."""


USER_FIELDS = (
    "user_id", "username", "first_name", "last_name", "employee_no", "department_id",
    "department_name", "designation", "role", "is_active", "must_change_password",
    "password_changed_at", "failed_attempts", "locked_until", "account_expires_at",
    "created_by", "created_at", "updated_at", "last_login_at", "notes",
)


class SessionStore(ABC):
    """One row per login (table login_sessions): when the session was last used. Times are naive UTC."""

    @abstractmethod
    def create(self, session_id: str, user_id: int, now: datetime) -> None:
        """Start a session (and forget the sessions that ended long ago)."""

    @abstractmethod
    def touch(self, session_id: str, user_id: int, now: datetime, cutoff: datetime | None, record: bool) -> str:
        """Check a session: "ok", "missing" (unknown, ended or another user's) or "idle" (last activity before
        `cutoff`; the session is ended). When "ok" and `record` is true the last activity becomes `now`."""

    @abstractmethod
    def end(self, session_id: str) -> bool:
        """End one session. True when it existed."""

    @abstractmethod
    def end_for_user(self, user_id: int) -> int:
        """End every session of a user (deactivated, password changed). Returns how many."""


class DepartmentStore(ABC):
    """Departments are dicts: department_id, name, is_active (and user_count in list_all)."""

    @abstractmethod
    def list_all(self) -> list[dict]: ...

    @abstractmethod
    def get(self, department_id: int) -> dict | None: ...

    @abstractmethod
    def find_by_name(self, name: str) -> dict | None:
        """Case-insensitive."""

    @abstractmethod
    def insert(self, name: str) -> int:
        """Returns the new department_id. Raises DuplicateDepartment."""

    @abstractmethod
    def update(self, department_id: int, name: str | None, is_active: bool | None) -> None:
        """Raises DuplicateDepartment when the name is taken."""


class PermissionStore(ABC):
    """Temporary permission grants. A grant is a dict: grant_id, user_id, permission, granted_by,
    granted_at, valid_from, valid_until, reason, revoked_at, revoked_by (+ granted_by_name in list_for_user_page)."""

    @abstractmethod
    def active(self, user_id: int, permission: str, now: datetime) -> dict | None:
        """The grant valid at `now` (the one ending last), or None."""

    @abstractmethod
    def list_for_user_page(self, user_id: int, page: int, page_size: int) -> tuple[list[dict], int]:
        """One page, newest first, with the name of the admin who granted it, and the total."""

    @abstractmethod
    def get(self, grant_id: int) -> dict | None: ...

    @abstractmethod
    def insert(self, user_id: int, permission: str, granted_by: int, now: datetime,
               valid_from: datetime, valid_until: datetime, reason: str | None) -> int: ...

    @abstractmethod
    def revoke(self, grant_id: int, revoked_by: int, now: datetime) -> None: ...

    @abstractmethod
    def expired_unlogged(self, now: datetime, since: datetime) -> list[tuple]:
        """Grants that ended (not revoked) between `since` and `now` and have no PERMISSION_EXPIRED audit
        row yet: (grant_id, user_id, username, role, valid_until)."""


# ------------------------------------------------------------------ audit, health

class AuditStore(ABC):
    """The audit log. Rows are only added; only delete_range() (the admin's archive flow) removes any."""

    @abstractmethod
    def write(self, row: dict) -> None:
        """Keys: event_time, user_id, username, user_role, action, target_type, target_id, success (bool),
        details (JSON text or None), ip_address, user_agent."""

    @abstractmethod
    def query(self, page: int, page_size: int, filters: dict) -> tuple[list[dict], int]:
        """One page (newest first) + the total. `filters` has the keys of AUDIT_FILTERS."""

    @abstractmethod
    def iter_all(self, batch: int, filters: dict) -> Iterator[dict]:
        """Every matching row, newest first (CSV export)."""

    @abstractmethod
    def month_summary(self, before: datetime, time_zone: str) -> list[dict]:
        """The calendar months (in `time_zone`) that have rows older than `before`:
        [{"month": "2026-09", "records": n}], oldest first."""

    @abstractmethod
    def count_range(self, start: datetime, end: datetime) -> int:
        """Rows with start <= event_time < end."""

    @abstractmethod
    def iter_range(self, start: datetime, end: datetime, batch: int) -> Iterator[dict]:
        """Rows with start <= event_time < end, oldest first (the archive). Same dicts as query()."""

    @abstractmethod
    def delete_range(self, start: datetime, end: datetime) -> int:
        """Removes rows with start <= event_time < end. Used ONLY by the admin's "Delete from database"."""


AUDIT_COLUMNS = ("audit_id", "event_time", "user_id", "username", "user_role", "action", "target_type",
                 "target_id", "success", "details", "ip_address", "user_agent")   # + full_name, department


class ChatStore(ABC):
    """Saved chats. Every method that takes user_id only ever sees that user's own, not-deleted chats
    (another user's chat looks like a missing one).

    A session is a dict: session_id, title, created_at, updated_at, attached_file_name, search_in (dict or None).
    A message is a dict: message_id, role, content, search_query, used_sources (list or None),
    other_sources (list or None), followups (list or None), answer_found (bool or None), model, created_at,
    scope / scope_file_name (older, unused), search_in (the exact selection used, dict or None)."""

    @abstractmethod
    def create_session(self, user_id: int, title: str, now: datetime) -> int: ...

    @abstractmethod
    def titles(self, user_id: int, session_ids: list[int]) -> dict[int, str]:
        """{session_id: title} of the user's own chats that still exist (not deleted)."""

    @abstractmethod
    def set_search_in(self, user_id: int, session_id: int, selection: dict | None) -> bool:
        """The "Search in" selection of this chat (JSON), restored when the chat is reopened."""

    @abstractmethod
    def set_attached(self, user_id: int, session_id: int, file_name: str | None) -> bool:
        """The file attached in this chat (None = none). False when the user has no such chat."""

    @abstractmethod
    def get_session(self, user_id: int, session_id: int) -> dict | None: ...

    @abstractmethod
    def list_sessions(self, user_id: int, page: int, page_size: int) -> tuple[list[dict], int]:
        """One page, most recently used first, plus the total."""

    @abstractmethod
    def rename_session(self, user_id: int, session_id: int, title: str) -> bool:
        """False when the user has no such chat."""

    @abstractmethod
    def delete_session(self, user_id: int, session_id: int) -> bool:
        """Soft delete (the row stays until the daily clean-up). False when the user has no such chat."""

    @abstractmethod
    def add_message(self, session_id: int, role: str, content: str, now: datetime, search_query: str | None = None,
                    used_sources: list | None = None, other_sources: list | None = None,
                    followups: list | None = None, answer_found: bool | None = None, model: str | None = None,
                    scope: str | None = None, scope_file_name: str | None = None,
                    search_in: dict | None = None) -> int:
        """Adds the message and sets the session's updated_at to `now`."""

    @abstractmethod
    def messages(self, session_id: int) -> list[dict]:
        """All messages, oldest first."""

    @abstractmethod
    def set_followups(self, session_id: int, message_id: int, questions: list[str]) -> bool:
        """Save the suggested follow-up questions of a saved answer (they arrive after the answer is saved)."""

    @abstractmethod
    def set_number_check(self, session_id: int, message_id: int, record: dict) -> bool:
        """Save what the number check found wrong in a saved answer (for review, never sent to the browser)."""

    @abstractmethod
    def add_more_followups(self, session_id: int, message_id: int, questions: list[str], rounds: int) -> bool:
        """Append `questions` to the message's followups and set its more_rounds to `rounds` ("What else can I ask?")."""

    @abstractmethod
    def recent_messages(self, session_id: int, count: int) -> list[dict]:
        """The last `count` messages, oldest first."""

    @abstractmethod
    def message_texts(self, message_ids: list[int]) -> dict[int, dict]:
        """{message_id: {"session_id", "role", "content"}} for the messages that still exist (any owner:
        the caller decides who may see them)."""

    @abstractmethod
    def month_summary(self, before: datetime, time_zone: str) -> list[dict]:
        """The calendar months in `time_zone` (of a chat's last use) of chats older than `before`:
        [{"month": "2026-09", "records": chats, "messages": n}], oldest first. Soft-deleted chats count too."""

    @abstractmethod
    def count_range(self, start: datetime, end: datetime) -> tuple[int, int]:
        """(chats, messages) of the chats last used in start <= updated_at < end."""

    @abstractmethod
    def iter_range(self, start: datetime, end: datetime) -> Iterator[dict]:
        """Every chat last used in the range, oldest first, with its owner and messages (the archive):
        {session_id, title, created_at, updated_at, is_deleted, user_id, username, employee_no, full_name,
        department, messages: [message dicts as in messages()]}."""

    @abstractmethod
    def delete_range(self, start: datetime, end: datetime) -> int:
        """Removes those chats and their messages. Used ONLY by the admin's "Delete from database"."""


class DatabaseHealth(ABC):
    @abstractmethod
    def counts(self) -> dict:
        """{"documents": n, "chunks": n}. Raises when the database cannot be reached."""


class StorageMonitor(ABC):
    """How much space the chatbot's data uses in the database."""

    @abstractmethod
    def usage(self) -> dict:
        """{"used_bytes": int,
            "breakdown": {"DOCUMENTS": b, "DOCUMENT_CHUNKS": b, "TEXT_INDEX": b, "AUDIT_LOG": b,
                          "CHAT_HISTORY": b, "OTHER": b},
            "other_tables": [{"name": str, "bytes": int}, ...],
            "largest_tables": [{"name": str, "bytes": int}, ...],
            "chunk_detail": {"table_bytes": b, "embedding_index_bytes": b, "text_index_bytes": b},
            "disk": {"available": bool, ...},   # the disk of the data directory: path, total, used and free bytes
            "chunk_count": int,                 # all stored chunks
            "ready_pages": int, "ready_chunks": int}   # pages and chunks of READY documents
        The breakdown adds up to used_bytes. DOCUMENT_CHUNKS includes its vectors and indexes, TEXT_INDEX is
        the keyword-search index."""


class ExampleStore(ABC):
    """The example questions of the welcome screen (written from the knowledge-base documents or typed by an administrator,
    see features/examples). A question has a source ('auto' / 'manual'), may be hidden (active False) or unverified, and may belong
    to no document ("general")."""

    @abstractmethod
    def eligible_chunks(self, doc_id: int, min_chars: int = 200) -> list[str]:
        """The chunk texts of a document in reading order (short chunks are skipped)."""

    @abstractmethod
    def document(self, doc_id: int) -> dict | None:
        """{file_name, source_type, status, file_type, page_count, chars} of a document, or None."""

    @abstractmethod
    def replace_auto(self, doc_id: int, items: list[dict]) -> int:
        """The automatic questions that are shown become `items` ({question, language, score}); hidden and manual ones stay."""

    @abstractmethod
    def add(self, doc_id: int | None, question: str, source: str, verified: bool, score: float | None, active: bool = True) -> int: ...

    @abstractmethod
    def update(self, question_id: int, **fields) -> bool:
        """Change question / verified / score / active."""

    @abstractmethod
    def get(self, question_id: int) -> dict | None: ...

    @abstractmethod
    def delete(self, question_id: int) -> bool:
        """Delete a question; for a document's question it is remembered so a rebuild never writes it again."""

    @abstractmethod
    def questions_of(self, doc_id: int) -> list[dict]: ...

    @abstractmethod
    def removed_questions(self, doc_id: int) -> list[str]: ...

    @abstractmethod
    def all_questions(self, exclude_doc: int | None = None) -> list[str]:
        """Every stored question (of the other documents when `exclude_doc` is given)."""

    @abstractmethod
    def documents_without_questions(self) -> list[dict]:
        """READY knowledge documents with no automatic question yet: [{doc_id, file_name}]."""

    @abstractmethod
    def active_for_welcome(self) -> list[dict]:
        """The shown questions of READY knowledge documents, and the general ones: [{id, doc_id, text}]."""

    @abstractmethod
    def pool(self) -> list[dict]:
        """For the admin page: [{doc_id, file_name, question | None}]; the general questions come last with doc_id None."""


class FeedbackStore(ABC):
    """Thumbs up / down on answers (table answer_feedback). A row is a self-contained snapshot."""

    @abstractmethod
    def answer_of(self, user_id: int, session_id: int, message_id: int) -> dict | None:
        """The snapshot of a saved answer, only when the chat is the user's own and not deleted: question, answer,
        search_query, sources, model, answer_found, number_check."""

    @abstractmethod
    def get(self, message_id: int, user_id: int) -> dict | None: ...

    @abstractmethod
    def get_by_id(self, feedback_id: int) -> dict | None: ...

    @abstractmethod
    def of_session(self, session_id: int, user_id: int) -> list[dict]: ...

    @abstractmethod
    def add(self, values: dict) -> int: ...

    @abstractmethod
    def change(self, feedback_id: int, values: dict) -> bool: ...

    @abstractmethod
    def remove(self, message_id: int, user_id: int) -> bool: ...

    @abstractmethod
    def page(self, page: int, page_size: int, **filters) -> tuple[list[dict], int]:
        """Newest first. Filters: rating, reason, document, department_id, status, date_from, date_to."""

    @abstractmethod
    def weekly(self, since: datetime, time_zone: str) -> list[tuple]:
        """[(Monday of the week in time_zone, thumbs up, thumbs down)]."""

    @abstractmethod
    def documents(self) -> tuple[list[str], list[str]]:
        """(document names in thumbs-down feedback, names of the READY knowledge documents)."""

    @abstractmethod
    def purge(self, before: datetime) -> int: ...


@dataclass
class Storage:
    """Everything the application needs from its database. Get it with backend.storage.storage()."""
    documents: DocumentStore
    chunks: ChunkSearch
    users: UserStore
    sessions: SessionStore
    departments: DepartmentStore
    permissions: PermissionStore
    audit: AuditStore
    chats: ChatStore
    health: DatabaseHealth
    monitor: StorageMonitor
    examples: ExampleStore
    feedback: FeedbackStore
