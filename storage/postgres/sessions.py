"""PostgreSQL: the login sessions (see backend/sql/postgres/11_login_sessions.sql). All timestamps are naive UTC."""
from __future__ import annotations

from datetime import timedelta

from backend.storage.base import SessionStore
from backend.storage.postgres.connection import transaction


class PostgresSessionStore(SessionStore):
    def create(self, session_id, user_id, now) -> None:
        with transaction() as conn:
            conn.execute("DELETE FROM login_sessions WHERE last_activity_at < %s", (now - timedelta(days=2),))
            conn.execute("INSERT INTO login_sessions (session_id, user_id, created_at, last_activity_at) VALUES (%s, %s, %s, %s)",
                         (session_id, user_id, now, now))

    def touch(self, session_id, user_id, now, cutoff, record) -> str:
        with transaction() as conn:
            row = conn.execute("SELECT last_activity_at FROM login_sessions WHERE session_id = %s AND user_id = %s",
                               (session_id, user_id)).fetchone()
            if row is None:
                return "missing"
            if cutoff is not None and _utc(row[0]) < cutoff:
                conn.execute("DELETE FROM login_sessions WHERE session_id = %s", (session_id,))
                return "idle"
            if record:
                conn.execute("UPDATE login_sessions SET last_activity_at = %s WHERE session_id = %s", (now, session_id))
            return "ok"

    def end(self, session_id) -> bool:
        with transaction() as conn:
            return conn.execute("DELETE FROM login_sessions WHERE session_id = %s", (session_id,)).rowcount > 0

    def end_for_user(self, user_id) -> int:
        with transaction() as conn:
            return conn.execute("DELETE FROM login_sessions WHERE user_id = %s", (user_id,)).rowcount


def _utc(value):
    """A database time as naive UTC (timestamptz comes back with a time zone)."""
    from datetime import timezone
    return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value
