"""Oracle: temporary permission grants (user_permissions table). All times are naive UTC."""
from __future__ import annotations

import oracledb

from backend.storage.base import PermissionStore
from backend.storage.oracle import tables as T
from backend.storage.oracle.connection import get_connection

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


class OraclePermissionStore(PermissionStore):
    def active(self, user_id, permission, now) -> dict | None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_COLUMNS} FROM {T.GRANTS} g WHERE g.user_id = :id AND g.permission = :p "
                    "AND g.revoked_at IS NULL AND g.valid_from <= :now AND g.valid_until > :now "
                    "ORDER BY g.valid_until DESC FETCH FIRST 1 ROWS ONLY",
                    {"id": user_id, "p": permission, "now": now},
                )
                row = cur.fetchone()
        return _grant(row) if row else None

    def list_for_user(self, user_id) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_COLUMNS}, TRIM(a.first_name || ' ' || a.last_name) FROM {T.GRANTS} g "
                    f"LEFT JOIN {T.USERS} a ON a.user_id = g.granted_by "
                    "WHERE g.user_id = :id ORDER BY g.grant_id DESC", {"id": user_id})
                return [_grant(r) for r in cur.fetchall()]

    def get(self, grant_id) -> dict | None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT {_COLUMNS} FROM {T.GRANTS} g WHERE g.grant_id = :id", {"id": grant_id})
                row = cur.fetchone()
        return _grant(row) if row else None

    def insert(self, user_id, permission, granted_by, now, valid_from, valid_until, reason) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                new_id = cur.var(oracledb.DB_TYPE_NUMBER)
                cur.execute(
                    f"INSERT INTO {T.GRANTS} (user_id, permission, granted_by, granted_at, valid_from, "
                    "valid_until, reason) VALUES (:u, :p, :granter, :now, :vf, :vu, :r) RETURNING grant_id INTO :id",
                    {"u": user_id, "p": permission, "granter": granted_by, "now": now,
                     "vf": valid_from, "vu": valid_until, "r": reason, "id": new_id},
                )
            conn.commit()
        return int(new_id.getvalue()[0])

    def revoke(self, grant_id, revoked_by, now) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.GRANTS} SET revoked_at = :now, revoked_by = :revoker WHERE grant_id = :id "
                    "AND revoked_at IS NULL", {"now": now, "revoker": revoked_by, "id": grant_id})
            conn.commit()

    def expired_unlogged(self, now, since) -> list[tuple]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT g.grant_id, g.user_id, u.username, u.role, g.valid_until FROM {T.GRANTS} g "
                    f"JOIN {T.USERS} u ON u.user_id = g.user_id "
                    "WHERE g.revoked_at IS NULL AND g.valid_until <= :now AND g.valid_until > :since "
                    f"AND NOT EXISTS (SELECT 1 FROM {T.AUDIT} a WHERE a.action = 'PERMISSION_EXPIRED' "
                    "AND a.target_type = 'PERMISSION' AND a.target_id = TO_CHAR(g.grant_id))",
                    {"now": now, "since": since},
                )
                return cur.fetchall()
