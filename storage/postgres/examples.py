"""PostgreSQL: the example questions of the welcome screen (example_questions, example_removed). Only questions of READY knowledge-base
documents (and "general" questions, which belong to no document) are ever shown. A document's questions go with it (ON DELETE
CASCADE). Every question removed from a document is remembered in example_removed, so an automatic rebuild never writes it again."""
from __future__ import annotations

from backend.storage.base import ExampleStore
from backend.storage.postgres.connection import transaction

_VISIBLE = "d.source_type = 'KNOWLEDGE' AND d.status = 'READY'"
_COLUMNS = "e.question_id, e.doc_id, e.question, e.source, e.active, e.verified, e.best_score, e.created_at, e.updated_at"


def _question(row) -> dict:
    return {"id": int(row[0]), "doc_id": None if row[1] is None else int(row[1]), "question": row[2], "source": row[3], "active": row[4],
            "verified": row[5], "score": row[6], "created_at": row[7], "updated_at": row[8]}


class PostgresExampleStore(ExampleStore):
    # ------------------------------------------------------------------------------------------ writing from a document
    def eligible_chunks(self, doc_id, min_chars=200) -> list[str]:
        with transaction() as conn:
            rows = conn.execute("SELECT chunk_text FROM document_chunks WHERE doc_id = %s AND length(chunk_text) >= %s "
                                "ORDER BY chunk_index", (doc_id, min_chars)).fetchall()
        return [r[0] for r in rows]

    def document(self, doc_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute(
                "SELECT d.file_name, d.source_type, d.status, d.file_type, d.page_count, "
                "COALESCE((SELECT SUM(length(c.chunk_text)) FROM document_chunks c WHERE c.doc_id = d.doc_id), 0) "
                "FROM documents d WHERE d.doc_id = %s", (doc_id,)).fetchone()
        return None if row is None else {"file_name": row[0], "source_type": row[1], "status": row[2], "file_type": row[3],
                                         "page_count": row[4], "chars": int(row[5])}

    def replace_auto(self, doc_id, items) -> int:
        """The automatic questions that are shown are replaced by `items`; hidden and manual questions stay."""
        with transaction() as conn:
            conn.execute("DELETE FROM example_questions WHERE doc_id = %s AND source = 'auto' AND active", (doc_id,))
            for item in items:
                conn.execute("INSERT INTO example_questions (doc_id, question, language, best_score, source, verified) "
                             "VALUES (%s, %s, %s, %s, 'auto', true)", (doc_id, item["question"], item.get("language") or "en", item.get("score")))
        return len(items)

    # ------------------------------------------------------------------------------------------------ one question
    def add(self, doc_id, question, source, verified, score, active=True) -> int:
        with transaction() as conn:
            return int(conn.execute(
                "INSERT INTO example_questions (doc_id, question, source, verified, best_score, active) VALUES (%s, %s, %s, %s, %s, %s) "
                "RETURNING question_id", (doc_id, question, source, verified, score, active)).fetchone()[0])

    def update(self, question_id, **fields) -> bool:
        columns = {"question": "question", "verified": "verified", "score": "best_score", "active": "active", "source": "source"}
        sets = [f"{columns[k]} = %s" for k in fields if k in columns]
        if not sets:
            return False
        values = [fields[k] for k in fields if k in columns]
        with transaction() as conn:
            return conn.execute(f"UPDATE example_questions SET {', '.join(sets)}, updated_at = now() WHERE question_id = %s",
                                (*values, question_id)).rowcount > 0

    def get(self, question_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute(f"SELECT {_COLUMNS}, d.file_name FROM example_questions e LEFT JOIN documents d ON d.doc_id = e.doc_id "
                               "WHERE e.question_id = %s", (question_id,)).fetchone()
        return None if row is None else {**_question(row), "file_name": row[9]}

    def delete(self, question_id) -> bool:
        """Delete a question and remember it for its document (an automatic rebuild never writes it again)."""
        with transaction() as conn:
            row = conn.execute("DELETE FROM example_questions WHERE question_id = %s RETURNING doc_id, question", (question_id,)).fetchone()
            if row is None:
                return False
            if row[0] is not None:
                conn.execute("INSERT INTO example_removed (doc_id, question) VALUES (%s, %s)", (row[0], row[1]))
            return True

    # ------------------------------------------------------------------------------------------------- lists
    def questions_of(self, doc_id) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(f"SELECT {_COLUMNS} FROM example_questions e WHERE e.doc_id = %s ORDER BY e.question_id", (doc_id,)).fetchall()
        return [_question(r) for r in rows]

    def removed_questions(self, doc_id) -> list[str]:
        with transaction() as conn:
            return [r[0] for r in conn.execute("SELECT question FROM example_removed WHERE doc_id = %s ORDER BY removed_id", (doc_id,)).fetchall()]

    def all_questions(self, exclude_doc=None) -> list[str]:
        with transaction() as conn:
            rows = conn.execute("SELECT question FROM example_questions WHERE doc_id IS DISTINCT FROM %s ORDER BY question_id", (exclude_doc,)).fetchall()
        return [r[0] for r in rows]

    def documents_without_questions(self) -> list[dict]:
        """READY knowledge documents that have no automatic question yet."""
        with transaction() as conn:
            rows = conn.execute(
                f"SELECT d.doc_id, d.file_name FROM documents d WHERE {_VISIBLE} AND NOT EXISTS "
                "(SELECT 1 FROM example_questions e WHERE e.doc_id = d.doc_id AND e.source = 'auto') ORDER BY d.doc_id").fetchall()
        return [{"doc_id": int(r[0]), "file_name": r[1]} for r in rows]

    def active_for_welcome(self) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(
                "SELECT e.question_id, e.doc_id, e.question FROM example_questions e LEFT JOIN documents d ON d.doc_id = e.doc_id "
                f"WHERE e.active AND (e.doc_id IS NULL OR ({_VISIBLE})) ORDER BY e.question_id").fetchall()
        return [{"id": int(r[0]), "doc_id": None if r[1] is None else int(r[1]), "text": r[2]} for r in rows]

    def pool(self) -> list[dict]:
        """For the admin page: one row per question of every READY knowledge document (question None for a document without any),
        then the general questions (doc_id None)."""
        with transaction() as conn:
            rows = conn.execute(
                f"SELECT d.doc_id, d.file_name, {_COLUMNS} FROM documents d LEFT JOIN example_questions e ON e.doc_id = d.doc_id "
                f"WHERE {_VISIBLE} ORDER BY d.file_name, d.doc_id, e.question_id").fetchall()
            general = conn.execute(f"SELECT {_COLUMNS} FROM example_questions e WHERE e.doc_id IS NULL ORDER BY e.question_id").fetchall()
        out = [{"doc_id": int(r[0]), "file_name": r[1], "question": None if r[2] is None else _question(r[2:])} for r in rows]
        out += [{"doc_id": None, "file_name": None, "question": _question(r)} for r in general]
        return out
