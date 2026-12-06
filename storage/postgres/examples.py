"""PostgreSQL: the example questions of the welcome screen (example_questions). Only questions of READY knowledge-base documents
are ever shown; a document's questions are deleted with it (ON DELETE CASCADE)."""
from __future__ import annotations

from backend.storage.base import ExampleStore
from backend.storage.postgres.connection import transaction

_VISIBLE = "d.source_type = 'KNOWLEDGE' AND d.status = 'READY'"


class PostgresExampleStore(ExampleStore):
    def sample_chunks(self, doc_id, count, min_chars=200) -> list[str]:
        with transaction() as conn:
            rows = conn.execute("SELECT chunk_text FROM document_chunks WHERE doc_id = %s AND length(chunk_text) >= %s "
                                "ORDER BY chunk_index", (doc_id, min_chars)).fetchall()
        texts = [r[0] for r in rows]
        if len(texts) <= count:
            return texts
        step = len(texts) / count                       # evenly spread over the whole document
        return [texts[int(i * step + step / 2)] for i in range(count)]

    def replace(self, doc_id, items) -> int:
        with transaction() as conn:
            conn.execute("DELETE FROM example_questions WHERE doc_id = %s", (doc_id,))
            for item in items:
                conn.execute("INSERT INTO example_questions (doc_id, question, language, best_score) VALUES (%s, %s, %s, %s)",
                             (doc_id, item["question"], item.get("language") or "en", item.get("score")))
        return len(items)

    def all_questions(self, exclude_doc=None) -> list[str]:
        with transaction() as conn:
            rows = conn.execute("SELECT question FROM example_questions WHERE doc_id IS DISTINCT FROM %s ORDER BY question_id", (exclude_doc,)).fetchall()
        return [r[0] for r in rows]

    def doc_ids_with_questions(self) -> set[int]:
        with transaction() as conn:
            return {int(r[0]) for r in conn.execute("SELECT DISTINCT doc_id FROM example_questions").fetchall()}

    def documents_without_questions(self) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(
                f"SELECT d.doc_id, d.file_name FROM documents d WHERE {_VISIBLE} "
                "AND NOT EXISTS (SELECT 1 FROM example_questions e WHERE e.doc_id = d.doc_id) ORDER BY d.doc_id").fetchall()
        return [{"doc_id": int(r[0]), "file_name": r[1]} for r in rows]

    def active_for_welcome(self) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(
                f"SELECT e.question_id, e.doc_id, e.question FROM example_questions e JOIN documents d ON d.doc_id = e.doc_id "
                f"WHERE e.active AND {_VISIBLE} ORDER BY e.question_id").fetchall()
        return [{"id": int(r[0]), "doc_id": int(r[1]), "text": r[2]} for r in rows]

    def pool(self) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(
                f"SELECT d.doc_id, d.file_name, e.question_id, e.question, e.language, e.best_score, e.active, e.created_at "
                f"FROM documents d LEFT JOIN example_questions e ON e.doc_id = d.doc_id WHERE {_VISIBLE} "
                "ORDER BY d.file_name, d.doc_id, e.question_id").fetchall()
        return [{"doc_id": int(r[0]), "file_name": r[1], "id": None if r[2] is None else int(r[2]), "question": r[3], "language": r[4],
                 "score": r[5], "active": r[6], "created_at": r[7]} for r in rows]

    def get(self, question_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute("SELECT e.question_id, e.doc_id, e.question, d.file_name FROM example_questions e "
                               "JOIN documents d ON d.doc_id = e.doc_id WHERE e.question_id = %s", (question_id,)).fetchone()
        return None if row is None else {"id": int(row[0]), "doc_id": int(row[1]), "question": row[2], "file_name": row[3]}

    def delete(self, question_id) -> bool:
        with transaction() as conn:
            return conn.execute("DELETE FROM example_questions WHERE question_id = %s", (question_id,)).rowcount > 0

    def document(self, doc_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute("SELECT file_name, source_type, status FROM documents WHERE doc_id = %s", (doc_id,)).fetchone()
        return None if row is None else {"file_name": row[0], "source_type": row[1], "status": row[2]}
