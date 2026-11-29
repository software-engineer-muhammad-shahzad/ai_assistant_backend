"""PostgreSQL: temporary permission grants (user_permissions table). All times are naive UTC.

The period rule (valid_until > valid_from) and the permission name are CHECK constraints of the table."""
from __future__ import annotations

from backend.storage.base import PermissionStore
from backend.storage.postgres.connection import transaction

_COLUMNS = ("g.grant_id, g.user_id, g.permission, g.granted_by, g.granted_at, g.valid_from, "
            "g.valid_until, g.reason, g.revoked_at, g.revoked_by")
_FIELDS = ("grant_id", "user_id", "permission", "granted_by", "granted_at", "valid_from",
           "valid_until", "reason", "revoked_at", "revoked_by")


def _grant(row) -> dict:
    data = dict(zip(_FIELDS, row[:10]))
    data["grant_id"], data["user_id"], data["granted_by"] = (
        int(data["grant_id"]), int(data["user_id"]), int(data["granted_by"]))
    if data["revoked_by"] is not None:
        data["revoked_by"] = int(data["revoked_by"])
    if len(row) > 10:
        data["granted_by_name"] = row[10]
    return data


class PostgresPermissionStore(PermissionStore):
    def active(self, user_id, permission, now) -> dict | None:
        with transaction() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM user_permissions g WHERE g.user_id = %(id)s AND g.permission = %(p)s "
                "AND g.revoked_at IS NULL AND g.valid_from <= %(now)s AND g.valid_until > %(now)s "
                "ORDER BY g.valid_until DESC LIMIT 1", {"id": user_id, "p": permission, "now": now}).fetchone()
        return _grant(row) if row else None

    def list_for_user_page(self, user_id, page, page_size) -> tuple[list[dict], int]:
        with transaction() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM user_permissions WHERE user_id = %s", (user_id,)).fetchone()[0])
            rows = conn.execute(
                f"SELECT {_COLUMNS}, TRIM(a.first_name || ' ' || a.last_name) FROM user_permissions g "
                "LEFT JOIN app_users a ON a.user_id = g.granted_by WHERE g.user_id = %(u)s ORDER BY g.grant_id DESC "
                "OFFSET %(off)s ROWS FETCH NEXT %(n)s ROWS ONLY",
                {"u": user_id, "off": (page - 1) * page_size, "n": page_size}).fetchall()
        return [_grant(r) for r in rows], total

    def get(self, grant_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute(f"SELECT {_COLUMNS} FROM user_permissions g WHERE g.grant_id = %s", (grant_id,)).fetchone()
        return _grant(row) if row else None

    def insert(self, user_id, permission, granted_by, now, valid_from, valid_until, reason) -> int:
        with transaction() as conn:
            return int(conn.execute(
                "INSERT INTO user_permissions (user_id, permission, granted_by, granted_at, valid_from, valid_until, reason) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING grant_id",
                (user_id, permission, granted_by, now, valid_from, valid_until, reason)).fetchone()[0])

    def revoke(self, grant_id, revoked_by, now) -> None:
        with transaction() as conn:
            conn.execute("UPDATE user_permissions SET revoked_at = %s, revoked_by = %s WHERE grant_id = %s AND revoked_at IS NULL",
                         (now, revoked_by, grant_id))

    def expired_unlogged(self, now, since) -> list[tuple]:
        with transaction() as conn:
            rows = conn.execute(
                "SELECT g.grant_id, g.user_id, u.username, u.role, g.valid_until FROM user_permissions g "
                "JOIN app_users u ON u.user_id = g.user_id "
                "WHERE g.revoked_at IS NULL AND g.valid_until <= %(now)s AND g.valid_until > %(since)s "
                "AND NOT EXISTS (SELECT 1 FROM audit_log a WHERE a.action = 'PERMISSION_EXPIRED' "
                "AND a.target_type = 'PERMISSION' AND a.target_id = g.grant_id::text)",
                {"now": now, "since": since}).fetchall()
        return [tuple(r) for r in rows]
