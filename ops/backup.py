"""Backup of the application's data, and a tested restore. Run from D:\\ai_assitant (see docs/backup_restore.md).

    python -m backend.ops.backup                               make a backup
    python -m backend.ops.backup --list                        show the existing backups
    python -m backend.ops.backup --test-restore [<folder>]     restore a backup (default: the newest) into a throwaway
                                                               database on the TEST server, check it, drop it again
    python -m backend.ops.backup --restore <name | latest>     replace the DAMAGED real database and files with a
                                                               backup, keeping the damaged copies (ops/restore.py)

One folder per run, BACKUP_DIR\\<YYYY-MM-DD_HHMM>\\ (local time):
    safety_ai.dump    pg_dump custom format (-Fc) of the database
    archives\\         a copy of ARCHIVE_DIR (chat and audit archives)
    user_uploads\\     a copy of USER_UPLOADS_DIR
    manifest.json     time, sizes, row counts, versions. No secrets.
A run writes into "<name>.incomplete" and renames the folder only when everything is complete and checked. Only then are
old backups removed: the newest BACKUP_KEEP are kept. Nothing else is ever deleted.

The database is only READ. The password goes to pg_dump in the environment of that child process (PGPASSWORD) and
nowhere else: it is never printed, logged or written to a file. Exit code 0 = success, 1 = failure (one line says why).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.core.config import BACKEND_DIR, settings

PROJECT_DIR = BACKEND_DIR.parent
APP_NAME = "ai-safety-assistant"
DUMP_NAME = "safety_ai.dump"
MANIFEST_NAME = "manifest.json"
LOG_NAME = "backup.log"
INCOMPLETE = ".incomplete"
FOLDER_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}(_\d{2})?$")
TABLES = ("departments", "app_users", "user_permissions", "audit_log", "chat_sessions", "chat_messages", "answer_feedback", "documents",
          "document_chunks")
# Tables added after the first backups were made: a database (or an older backup) may not have them yet. Every other
# table must be there.
OPTIONAL_TABLES = ("answer_feedback",)          # sql/postgres/14_feedback.sql
PG_MAJOR = 19
PAKISTAN = timezone(timedelta(hours=5))            # Pakistan has no daylight saving time
DUMP_TIMEOUT_SECONDS = 3600
# the throwaway server of the tests (tests/pg_test_server.py): the only place a test restore may write to
TEST_SERVER_SCRIPT = BACKEND_DIR / "tests" / "pg_test_server.py"
TEST_SERVER_PORT = 55432
TEST_SERVER_HOST = "127.0.0.1"
RESTORE_DATABASE = "restore_check"


class BackupError(Exception):
    """Why a run failed. The message is one line and holds no secret."""


def tables_of(rows: dict) -> list[str]:
    """The tables a backup (its manifest's row counts) must hold, in the order of TABLES."""
    return [t for t in TABLES if t in rows or t not in OPTIONAL_TABLES]


# ====================================================================== helpers

def _scrub(text: str) -> str:
    """The first line of a message, without any secret value."""
    for secret in (settings.pg_password, settings.jwt_secret):
        if secret:
            text = text.replace(secret, "***")
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    return (lines[0] if lines else "")[:400]


def _reason(exc: BaseException) -> str:
    if isinstance(exc, BackupError):
        return _scrub(str(exc))
    return _scrub(f"{type(exc).__name__}: {exc}")


def _tool(name: str) -> str:
    path = Path(settings.pg_bin) / (name + (".exe" if os.name == "nt" else ""))
    if not path.is_file():
        raise BackupError(f"{name} was not found in PG_BIN ({settings.pg_bin})")
    return str(path)


def _run(arguments: list[str], environment: dict, timeout: int = DUMP_TIMEOUT_SECONDS) -> subprocess.CompletedProcess:
    """Run a PostgreSQL tool. The password is never among the arguments."""
    return subprocess.run(arguments, env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout)


def _checked(arguments: list[str], environment: dict) -> str:
    result = _run(arguments, environment)
    if result.returncode != 0:
        errors = (result.stderr or result.stdout or "").strip().splitlines()
        name = Path(arguments[0]).stem
        raise BackupError(f"{name} failed (exit code {result.returncode}): {_scrub(errors[0] if errors else 'no message')}")
    return result.stdout


def _environment(password: str | None) -> dict:
    """The environment of a child process: PGPASSWORD only when a password is given, never one inherited from outside."""
    environment = {k: v for k, v in os.environ.items() if k.upper() not in ("PGPASSWORD", "PGSERVICE", "PGOPTIONS")}
    if password:
        environment["PGPASSWORD"] = password
    return environment


def _folder_size(folder: Path) -> tuple[int, int]:
    """(number of files, bytes) under the folder."""
    files = [p for p in folder.rglob("*") if p.is_file()] if folder.is_dir() else []
    return len(files), sum(p.stat().st_size for p in files)


def _size_text(size: int) -> str:
    return f"{size / 1048576:.2f} MB" if size >= 1048576 else f"{size / 1024:.1f} KB"


def _git_commit(folder: Path) -> dict | None:
    try:
        commit = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        changes = subprocess.run(["git", "-C", str(folder), "status", "--porcelain"], capture_output=True, text=True,
                                 timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if commit.returncode != 0:
        return None
    return {"commit": commit.stdout.strip(), "uncommitted_changes": bool(changes.stdout.strip())}


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def _backup_root() -> Path:
    root = Path(settings.backup_dir)
    if _inside(root, PROJECT_DIR):
        raise BackupError(f"BACKUP_DIR must be outside the project ({PROJECT_DIR})")
    for name, source in (("ARCHIVE_DIR", settings.archive_dir), ("USER_UPLOADS_DIR", settings.user_uploads_dir)):
        if _inside(root, Path(source)):
            raise BackupError(f"BACKUP_DIR must not be inside {name}")
    return root


def _log(root: Path, line: str) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / LOG_NAME).open("a", encoding="utf-8") as log:
            log.write(f"{datetime.now(PAKISTAN):%Y-%m-%d %H:%M:%S} +05:00  {line}\n")
    except OSError as exc:
        print(f"(could not write {LOG_NAME}: {_reason(exc)})", flush=True)


def read_manifest(folder: Path) -> dict | None:
    """The manifest of a complete backup of this application, else None."""
    try:
        manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) and manifest.get("app") == APP_NAME else None


def backups(root: Path) -> list[Path]:
    """The complete backups, oldest first. Only folders with the backup name AND this application's manifest count."""
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if p.is_dir() and FOLDER_NAME.match(p.name) and read_manifest(p)),
                  key=lambda p: p.name)


def apply_retention(root: Path, keep: int, newest: Path) -> list[str]:
    """Delete the backups beyond the newest `keep` (never `newest`, never anything that is not a complete backup)."""
    old = [p for p in backups(root) if p.name != newest.name]
    remove = old[: max(len(old) - (keep - 1), 0)]
    for folder in remove:
        shutil.rmtree(folder)
    return [p.name for p in remove]


# ====================================================================== make a backup

def _dump(folder: Path) -> dict:
    """Dump the database and count its rows in ONE snapshot, so the manifest describes exactly what is in the dump."""
    import psycopg

    pg_dump, pg_restore = _tool("pg_dump"), _tool("pg_restore")
    version = _checked([pg_dump, "--version"], _environment(None)).strip()
    found = re.search(r"(\d+)(?:\.\d+)?", version.split(")")[-1])
    if not found or int(found.group(1)) != PG_MAJOR:
        raise BackupError(f"pg_dump major version {PG_MAJOR} is needed, found: {_scrub(version)}")
    dump = folder / DUMP_NAME
    with psycopg.connect(host=settings.pg_host, port=settings.pg_port, dbname=settings.pg_database, user=settings.pg_user,
                         password=settings.pg_password or None, connect_timeout=10, autocommit=True) as conn:
        conn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snapshot = conn.execute("SELECT pg_export_snapshot()").fetchone()[0]
        database_size = int(conn.execute("SELECT pg_database_size(current_database())").fetchone()[0])
        server_version = conn.execute("SHOW server_version").fetchone()[0]
        present = [t for t in TABLES if t not in OPTIONAL_TABLES
                   or conn.execute("SELECT to_regclass(%s)", (f"public.{t}",)).fetchone()[0] is not None]
        rows = {t: int(conn.execute(f"SELECT COUNT(*) FROM public.{t}").fetchone()[0]) for t in present}
        _checked([pg_dump, "-Fc", "--no-password", f"--snapshot={snapshot}", "-h", settings.pg_host,
                  "-p", str(settings.pg_port), "-U", settings.pg_user, "-f", str(dump), settings.pg_database],
                 _environment(settings.pg_password))
        conn.execute("ROLLBACK")
    if not dump.is_file() or dump.stat().st_size == 0:
        raise BackupError("pg_dump reported success but wrote no dump file")
    listing = _checked([pg_restore, "--list", str(dump)], _environment(None))
    missing = [t for t in rows if not re.search(rf"\bTABLE DATA public {t}\b", listing)]
    if missing:
        raise BackupError(f"the dump is readable but holds no data entry for: {', '.join(missing)}")
    return {"database": {"name": settings.pg_database, "server_version": server_version, "size_bytes": database_size},
            "rows": rows, "dump": {"file": DUMP_NAME, "size_bytes": dump.stat().st_size, "format": "custom (-Fc)"},
            "pg_dump_version": version}


def _copy(source: str, target: Path) -> dict:
    """Copy a data folder (an empty folder when the source does not exist yet)."""
    origin = Path(source)
    if origin.is_dir():
        shutil.copytree(origin, target)
    else:
        target.mkdir(parents=True)
    files, size = _folder_size(target)
    return {"source": str(origin), "source_exists": origin.is_dir(), "files": files, "size_bytes": size}


def make_backup() -> int:
    root = Path(settings.backup_dir)
    try:
        root = _backup_root()
        root.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        base = now.astimezone(PAKISTAN).strftime("%Y-%m-%d_%H%M")
        name, number = base, 1
        while (root / name).exists() or (root / (name + INCOMPLETE)).exists():
            number += 1
            name = f"{base}_{number:02d}"
        working = root / (name + INCOMPLETE)
        working.mkdir()
        print(f"Backup {name} -> {root}", flush=True)
        database = _dump(working)
        print(f"  database: {_size_text(database['database']['size_bytes'])}, dump "
              f"{_size_text(database['dump']['size_bytes'])}, readable (pg_restore --list)", flush=True)
        parts = {"archives": _copy(settings.archive_dir, working / "archives"),
                 "user_uploads": _copy(settings.user_uploads_dir, working / "user_uploads")}
        for part, info in parts.items():
            print(f"  {part}: {info['files']} file(s), {_size_text(info['size_bytes'])}"
                  + ("" if info["source_exists"] else "  (the folder does not exist yet)"), flush=True)
        manifest = {"app": APP_NAME, "created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "created_pakistan": now.astimezone(PAKISTAN).strftime("%Y-%m-%d %H:%M:%S +05:00"),
                    **database, "parts": parts,
                    "git": {"root": _git_commit(PROJECT_DIR), "backend": _git_commit(BACKEND_DIR)}}
        (working / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        final = root / name
        working.rename(final)
    except Exception as exc:
        reason = _reason(exc)
        _log(root, f"FAILED  {reason}")
        print(f"BACKUP FAILED: {reason}", flush=True)
        return 1
    files, size = _folder_size(final)
    print("  rows: " + ", ".join(f"{t} {n}" for t, n in database["rows"].items()), flush=True)
    try:
        removed = apply_retention(root, settings.backup_keep, final)
    except Exception as exc:
        reason = f"the backup {name} is complete, but old backups could not be removed: {_reason(exc)}"
        _log(root, f"FAILED  {reason}")
        print(f"BACKUP FAILED: {reason}", flush=True)
        return 1
    kept = len(backups(root))
    print(f"  kept {kept} backup(s) (BACKUP_KEEP {settings.backup_keep}); removed: {', '.join(removed) or 'none'}", flush=True)
    _log(root, f"OK  {name}  {files} files  {_size_text(size)}  rows {sum(database['rows'].values())}  "
               f"removed {len(removed)}")
    print(f"BACKUP OK: {final} ({_size_text(size)})", flush=True)
    return 0


def list_backups() -> int:
    root = Path(settings.backup_dir)
    complete = backups(root)
    print(f"Backups in {root} (keeping the newest {settings.backup_keep}):")
    if not complete:
        print("  none")
    for folder in reversed(complete):
        manifest = read_manifest(folder)
        _, size = _folder_size(folder)
        rows = manifest.get("rows", {})
        print(f"  {folder.name}  {manifest.get('created_pakistan', '?')}  {_size_text(size):>10}  "
              f"documents {rows.get('documents', '?')}, chunks {rows.get('document_chunks', '?')}, "
              f"messages {rows.get('chat_messages', '?')}, audit {rows.get('audit_log', '?')}, "
              f"uploads {manifest.get('parts', {}).get('user_uploads', {}).get('files', '?')} file(s)")
    unfinished = sorted(p.name for p in root.glob("*" + INCOMPLETE)) if root.is_dir() else []
    if unfinished:
        print(f"  NOT complete (a run failed or is still running; never deleted automatically): {', '.join(unfinished)}")
    return 0


# ====================================================================== test restore (throwaway server only)

def test_server_port() -> int:
    return int(os.environ.get("PG_TEST_PORT") or TEST_SERVER_PORT)


def check_restore_port(port: int) -> None:
    """A test restore writes: only the port of the throwaway test server is accepted, never a port of the real server."""
    if port in (5432, settings.pg_port) and port != test_server_port():
        raise BackupError(f"port {port} is the real PostgreSQL: a test restore only uses the test server")
    if port == 5432 or port != test_server_port():
        raise BackupError(f"port {port} refused: a test restore only uses the test server (port {test_server_port()})")


def _server(action: str, port: int) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TEST_SERVER_SCRIPT), action], capture_output=True, text=True, timeout=180,
                          env={**_environment(None), "PG_TEST_PORT": str(port), "PG_BIN": settings.pg_bin})


def _connect(port: int, database: str):
    import psycopg
    return psycopg.connect(host=TEST_SERVER_HOST, port=port, dbname=database, user="postgres", connect_timeout=10,
                           autocommit=True)


def _check_is_test_server(conn) -> None:
    """The server on this port must be the throwaway one: its data folder is the test folder in the temp directory."""
    folder = Path(conn.execute("SHOW data_directory").fetchone()[0])
    if folder.name.lower() != "safety_pg_test":
        raise BackupError("the server on the test port is not the throwaway test server: nothing was restored")


def _restore_and_check(folder: Path, manifest: dict, port: int) -> list[str]:
    """Restore into restore_check and compare. Returns the problems found (empty = good)."""
    problems: list[str] = []
    dump = folder / DUMP_NAME
    if not dump.is_file():
        raise BackupError(f"{DUMP_NAME} is missing in {folder}")
    with _connect(port, "postgres") as admin:
        _check_is_test_server(admin)
        admin.execute("DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'safety_app') "
                      "THEN CREATE ROLE safety_app LOGIN; END IF; END $$")
        admin.execute(f"DROP DATABASE IF EXISTS {RESTORE_DATABASE} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {RESTORE_DATABASE} OWNER safety_app TEMPLATE template0 ENCODING 'UTF8' "
                      "LOCALE_PROVIDER icu ICU_LOCALE 'en-US'")
    try:
        with _connect(port, RESTORE_DATABASE) as conn:
            conn.execute("CREATE EXTENSION vector")
        _checked([_tool("pg_restore"), "--exit-on-error", "--no-password", "-h", TEST_SERVER_HOST, "-p", str(port),
                  "-U", "postgres", "-d", RESTORE_DATABASE, str(dump)], _environment(None))
        print(f"  restored into {RESTORE_DATABASE} on {TEST_SERVER_HOST}:{port}", flush=True)
        with _connect(port, RESTORE_DATABASE) as conn:
            print(f"  {'table':<20}{'manifest':>10}{'restored':>10}")
            for table in tables_of(manifest["rows"]):
                expected = manifest["rows"].get(table)
                found = conn.execute(f"SELECT COUNT(*) FROM public.{table}").fetchone()[0]
                print(f"  {table:<20}{expected!s:>10}{found:>10}" + ("" if expected == found else "   DIFFERENT"))
                if expected != found:
                    problems.append(f"{table}: {found} rows, the manifest says {expected}")
            indexes = dict(conn.execute("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'").fetchall())
            for index, method in (("idx_chunks_embedding", "hnsw"), ("idx_chunks_tsv", "gin")):
                present = f"using {method}" in indexes.get(index, "").lower()
                print(f"  index {index} ({method}): {'present' if present else 'MISSING'}")
                if not present:
                    problems.append(f"the index {index} is missing")
            stored = conn.execute("SELECT chunk_id, embedding::text FROM document_chunks ORDER BY chunk_id LIMIT 1").fetchone()
            query = stored[1] if stored else "[" + ",".join(["1"] + ["0"] * 1023) + "]"
            hits = conn.execute("SELECT chunk_id, embedding <=> %(q)s::vector FROM document_chunks "
                                "ORDER BY embedding <=> %(q)s::vector LIMIT 5", {"q": query}).fetchall()
            if stored:
                good = bool(hits) and hits[0][1] < 0.001
                print(f"  vector search: {len(hits)} result(s), nearest distance "
                      f"{hits[0][1] if hits else float('nan'):.6f}" + ("" if good else "   WRONG"))
                if not good:
                    problems.append("the vector search did not find the stored embedding")
            else:
                print("  vector search: ran (the backup holds no chunks)")
    finally:
        with _connect(port, "postgres") as admin:
            _check_is_test_server(admin)
            admin.execute(f"DROP DATABASE IF EXISTS {RESTORE_DATABASE} WITH (FORCE)")
        print(f"  {RESTORE_DATABASE} dropped", flush=True)
    return problems


def test_restore(folder: str | None = None, port: int | None = None) -> int:
    started = False
    try:
        port = test_server_port() if port is None else port
        check_restore_port(port)
        if folder:
            chosen = Path(folder)
        else:
            complete = backups(Path(settings.backup_dir))
            if not complete:
                raise BackupError(f"there is no backup in {settings.backup_dir}")
            chosen = complete[-1]
        manifest = read_manifest(chosen)
        if manifest is None:
            raise BackupError(f"{chosen} is not a complete backup (no readable {MANIFEST_NAME})")
        print(f"Test restore of {chosen}", flush=True)
        problems = []
        for part, info in manifest.get("parts", {}).items():
            files, size = _folder_size(chosen / part)
            same = (files, size) == (info["files"], info["size_bytes"])
            print(f"  {part}: {files} file(s), {_size_text(size)}" + ("" if same else "   DIFFERENT from the manifest"))
            if not same:
                problems.append(f"{part}: the folder does not match the manifest")
        if "running" not in _server("status", port).stdout:
            if _server("start", port).returncode != 0:
                raise BackupError("the throwaway test server could not be started (tests/pg_test_server.py)")
            started = True
            print("  test server started", flush=True)
        problems += _restore_and_check(chosen, manifest, port)
        if problems:
            raise BackupError("; ".join(problems))
    except Exception as exc:
        print(f"TEST RESTORE FAILED: {_reason(exc)}", flush=True)
        return 1
    finally:
        if started:
            _server("stop", port)
            print("  test server stopped", flush=True)
    print(f"TEST RESTORE OK: {chosen.name}", flush=True)
    return 0


# ====================================================================== command line

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.ops.backup", description="Back up the application's data.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="show the existing backups")
    action.add_argument("--test-restore", nargs="?", const="", metavar="FOLDER",
                        help="restore a backup (default: the newest) into a throwaway database on the test server")
    action.add_argument("--restore", metavar="NAME", help="replace the damaged database and files with the backup "
                        "NAME (or 'latest'); asks before changing anything")
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if args.restore is not None:
        from backend.ops import restore
        return restore.restore(args.restore)
    if args.list:
        return list_backups()
    if args.test_restore is not None:
        return test_restore(args.test_restore or None)
    return make_backup()


if __name__ == "__main__":
    raise SystemExit(main())
