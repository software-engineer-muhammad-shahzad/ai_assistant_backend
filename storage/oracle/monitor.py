"""Oracle: how much space the chatbot's tables, vectors and indexes use (user_segments).

Oracle Free limits the user data of the whole database to 12 GB. This measures the segments of the
application's own schema (the only schema the chatbot writes to).
"""
from __future__ import annotations

from backend.storage.base import StorageMonitor
from backend.storage.oracle import tables as T
from backend.storage.oracle.connection import get_connection

# Every segment is attributed to the TABLE it belongs to: the table itself, its indexes (user_indexes) and its
# LOB segments / LOB indexes (user_lobs; this is where chunk_text and the vectors live).
_SEGMENTS_SQL = """
    SELECT COALESCE(l.table_name, i.table_name, s.segment_name) AS owner_table, SUM(s.bytes)
    FROM user_segments s
    LEFT JOIN user_lobs l ON s.segment_name IN (l.segment_name, l.index_name)
    LEFT JOIN user_indexes i ON i.index_name = s.segment_name
    GROUP BY COALESCE(l.table_name, i.table_name, s.segment_name)
"""


class OracleStorageMonitor(StorageMonitor):
    def usage(self) -> dict:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(_SEGMENTS_SQL)
                per_table = {name: int(size) for name, size in cur.fetchall()}
                cur.execute(f"SELECT COUNT(*) FROM {T.CHUNKS}")
                chunk_count = int(cur.fetchone()[0])
                cur.execute(
                    f"SELECT NVL(SUM(page_count), 0), NVL(SUM(chunk_count), 0) FROM {T.DOCUMENTS} "
                    "WHERE status = 'READY'")
                pages, chunks = cur.fetchone()

        documents, document_chunks, audit = T.DOCUMENTS.upper(), T.CHUNKS.upper(), T.AUDIT.upper()
        chats = (T.CHAT_SESSIONS.upper(), T.CHAT_MESSAGES.upper())
        breakdown = {"DOCUMENTS": 0, "DOCUMENT_CHUNKS": 0, "TEXT_INDEX": 0, "AUDIT_LOG": 0, "CHAT_HISTORY": 0, "OTHER": 0}
        other_tables = []
        for name, size in per_table.items():
            if name == documents:
                breakdown["DOCUMENTS"] += size
            elif name == document_chunks:
                breakdown["DOCUMENT_CHUNKS"] += size
            elif name.startswith("DR$"):          # Oracle Text index tables (DR$<index>$I, $K, $N ...)
                breakdown["TEXT_INDEX"] += size
            elif name == audit:
                breakdown["AUDIT_LOG"] += size
            elif name in chats:
                breakdown["CHAT_HISTORY"] += size
            else:
                breakdown["OTHER"] += size
                other_tables.append({"name": name, "bytes": size})
        other_tables.sort(key=lambda t: -t["bytes"])
        return {
            "used_bytes": sum(per_table.values()),
            "breakdown": breakdown,
            "other_tables": other_tables,
            "chunk_count": chunk_count,
            "ready_pages": int(pages),
            "ready_chunks": int(chunks),
        }
