"""One-command restore of a backup over a DAMAGED database, while PostgreSQL itself still runs.

    python -m backend.ops.backup --restore <backup folder name | latest>

It never deletes anything that exists: the damaged database is RENAMED to <name>_damaged_<time>, the damaged file
folders are renamed the same way, and a new database is created with the same encoding and locale and filled from the
dump. If anything fails after the first change, everything is put back as it was. Rebuilding a lost computer is not
covered (docs/backup_restore.md has the manual steps).

The password of the PostgreSQL administrator (PG_ADMIN_USER) is asked when needed, passed to child processes only in
their environment (PGPASSWORD), and never printed, logged or written anywhere.
"""
from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from backend.core.config import settings
from backend.ops import backup
from backend.ops.backup import PAKISTAN, TABLES, BackupError

APP_HEALTH_URL = "http://localhost:8000/api/health"
APP_CHECK_SECONDS = 3
TASK_NAME = "AI Safety Assistant backup"
CONFIRM_WORD = "RESTORE"
# the identity column of every table of TABLES
KEYS = {"departments": "department_id", "app_users": "user_id", "user_permissions": "grant_id", "audit_log": "audit_id",
        "chat_sessions": "session_id", "chat_messages": "message_id", "answer_feedback": "feedback_id",
        "documents": "doc_id", "document_chunks": "chunk_id"}


def say(text: str = "") -> None:
    print(text, flush=True)


# ====================================================================== guards and helpers

def backend_is_running() -> bool:
    """True when something answers GET /api/health on this computer (any status, or a connection that stays silent)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(APP_HEALTH_URL, timeout=APP_CHECK_SECONDS):
            return True
    except urllib.error.HTTPError:
        return True
    except urllib.error.URLError:           # nothing is listening
        return False
    except OSError:                         # connected, but no proper answer
        return True


def choose_backup(name: str) -> tuple[Path, dict]:
    """The complete, readable backup that was asked for: (folder, manifest)."""
    root = Path(settings.backup_dir)
    if name.lower() == "latest":
        complete = backup.backups(root)
        if not complete:
            raise BackupError(f"there is no complete backup in {root}")
        folder = complete[-1]
    else:
        folder = root / name
        if name.endswith(backup.INCOMPLETE):
            raise BackupError(f"{name} is not complete (a run that failed): it cannot be restored")
        if not backup.FOLDER_NAME.match(name):
            raise BackupError(f"'{name}' is not the name of a backup folder (see --list), and not 'latest'")
        if not folder.is_dir():
            raise BackupError(f"there is no backup folder {folder}")
    manifest = backup.read_manifest(folder)
    if manifest is None or set(manifest.get("rows", {})) != set(backup.tables_of(manifest.get("rows", {}))):
        raise BackupError(f"{folder.name} is not a complete backup (the manifest is missing or unreadable)")
    if not (folder / backup.DUMP_NAME).is_file():
        raise BackupError(f"{backup.DUMP_NAME} is missing in {folder.name}")
    for part in ("user_uploads", "archives"):
        expected = manifest.get("parts", {}).get(part)
        if expected is None or not (folder / part).is_dir() \
                or backup._folder_size(folder / part) != (expected["files"], expected["size_bytes"]):
            raise BackupError(f"the folder {part} of {folder.name} does not match its manifest")
    return folder, manifest


def readable_dump_list(dump: Path, tables: list[str]) -> str:
    """pg_restore --list of the dump (proves it is readable and holds the data of every one of `tables`)."""
    listing = backup._checked([backup._tool("pg_restore"), "--list", str(dump)], backup._environment(None))
    missing = [t for t in tables if f"TABLE DATA public {t} " not in listing]
    if missing:
        raise BackupError(f"the dump holds no data entry for: {', '.join(missing)}")
    return listing


def _task_state() -> str | None:
    """The state of the scheduled backup task ("Ready", "Disabled", ...), or None when there is none."""
    if os.name != "nt":
        return None
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         f"$t = Get-ScheduledTask -TaskName '{TASK_NAME}' -ErrorAction SilentlyContinue; if ($t) {{ \"$($t.State)\" }}"],
        capture_output=True, text=True, timeout=60)
    return result.stdout.strip() or None


def _task_enable(enabled: bool) -> bool:
    """Enable or disable the task; False when Windows does not allow it."""
    verb = "Enable" if enabled else "Disable"
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         f"{verb}-ScheduledTask -TaskName '{TASK_NAME}' -ErrorAction Stop | Out-Null"],
        capture_output=True, text=True, timeout=60)
    return result.returncode == 0


def _app_connect(database: str):
    import psycopg
    return psycopg.connect(host=settings.pg_host, port=settings.pg_port, dbname=database, user=settings.pg_user,
                           password=settings.pg_password or None, connect_timeout=10, autocommit=True)


def _admin_connect(database: str, password: str):
    import psycopg
    return psycopg.connect(host=settings.pg_host, port=settings.pg_port, dbname=database, user=settings.pg_admin_user,
                           password=password or None, connect_timeout=10, autocommit=True)


def current_counts(database: str) -> dict[str, str]:
    """Rows of every table now, for the screen; a table that cannot be read says so."""
    counts = {t: "?" for t in TABLES}
    try:
        with _app_connect(database) as conn:
            for table in TABLES:
                try:
                    counts[table] = str(conn.execute(f"SELECT COUNT(*) FROM public.{table}").fetchone()[0])
                except Exception:
                    counts[table] = "unreadable"
    except Exception as exc:
        say(f"  (the current database cannot be read: {backup._reason(exc)})")
    return counts


def _free_name(wanted: str, taken) -> str:
    """`wanted`, or wanted_2, wanted_3 ... : nothing that exists is ever overwritten."""
    name, number = wanted, 1
    while taken(name):
        number += 1
        name = f"{wanted}_{number}"
    return name


# ====================================================================== the database

def read_locale(admin, database: str) -> dict:
    row = admin.execute(
        "SELECT pg_encoding_to_char(encoding), datlocprovider, datcollate, datctype, datlocale, daticurules "
        "FROM pg_database WHERE datname = %s", (database,)).fetchone()
    if row is None:
        raise BackupError(f"the database {database} does not exist: this command only replaces an existing, damaged "
                          "database (see the manual steps in docs/backup_restore.md)")
    return dict(zip(("encoding", "provider", "collate", "ctype", "locale", "icu_rules"), row))


def create_statement(database: str, owner: str, locale: dict):
    """CREATE DATABASE with the same encoding and locale as the database it replaces."""
    from psycopg import sql

    parts = [sql.SQL("CREATE DATABASE {} OWNER {} TEMPLATE template0 ENCODING {}").format(
        sql.Identifier(database), sql.Identifier(owner), sql.Literal(locale["encoding"]))]
    provider = {"c": "libc", "i": "icu", "b": "builtin"}.get(locale["provider"])
    if provider is None:
        raise BackupError(f"unknown locale provider '{locale['provider']}' of the current database")
    parts.append(sql.SQL("LOCALE_PROVIDER " + provider))
    parts.append(sql.SQL("LC_COLLATE {} LC_CTYPE {}").format(sql.Literal(locale["collate"]), sql.Literal(locale["ctype"])))
    if provider == "icu":
        parts.append(sql.SQL("ICU_LOCALE {}").format(sql.Literal(locale["locale"])))
        if locale["icu_rules"]:
            parts.append(sql.SQL("ICU_RULES {}").format(sql.Literal(locale["icu_rules"])))
    elif provider == "builtin":
        parts.append(sql.SQL("BUILTIN_LOCALE {}").format(sql.Literal(locale["locale"])))
    return sql.SQL(" ").join(parts)


def _database_exists(admin, name: str) -> bool:
    return admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is not None


def _rename_database(admin, old: str, new: str) -> None:
    """End every connection to `old` and rename it. New connections are blocked while this happens."""
    from psycopg import errors, sql

    admin.execute(sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS false").format(sql.Identifier(old)))
    try:
        for attempt in range(5):
            admin.execute("SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity WHERE datname = %s "
                          "AND pid <> pg_backend_pid()", (old,))
            try:
                admin.execute(sql.SQL("ALTER DATABASE {} RENAME TO {}").format(sql.Identifier(old), sql.Identifier(new)))
                break
            except errors.ObjectInUse:
                if attempt == 4:
                    raise
    except BaseException:
        admin.execute(sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(sql.Identifier(old)))
        raise
    admin.execute(sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(sql.Identifier(new)))


def _drop_database(admin, name: str) -> None:
    from psycopg import sql
    admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def _restore_dump(dump: Path, listing: str, database: str, password: str) -> None:
    """pg_restore as the administrator, creating the objects as the owner. The comment on the extension is left out:
    only the owner of the extension (the administrator) could set it, and the new extension has it already."""
    wanted = "\n".join((";" + line) if " COMMENT - EXTENSION " in line else line for line in listing.splitlines())
    with tempfile.TemporaryDirectory() as folder:
        entries = Path(folder) / "restore.list"
        entries.write_text(wanted + "\n", encoding="utf-8")
        backup._checked(
            [backup._tool("pg_restore"), "--no-owner", f"--role={settings.pg_user}", "--exit-on-error", "--no-password",
             "-L", str(entries), "-h", settings.pg_host, "-p", str(settings.pg_port), "-U", settings.pg_admin_user,
             "-d", database, str(dump)], backup._environment(password))


def check_restored(database: str, manifest: dict) -> list[str]:
    """Check the new database as the application's own role. Returns the problems (empty = good)."""
    problems: list[str] = []
    with _app_connect(database) as conn:
        say(f"  {'table':<20}{'backup':>8}{'restored':>10}{'highest id':>12}{'next id':>9}")
        tables = backup.tables_of(manifest["rows"])
        for table in tables:
            key = KEYS[table]
            count, highest = conn.execute(f"SELECT COUNT(*), COALESCE(MAX({key}), 0) FROM public.{table}").fetchone()
            sequence = conn.execute("SELECT pg_get_serial_sequence(%s, %s)", (f"public.{table}", key)).fetchone()[0]
            last, called = conn.execute(f"SELECT last_value, is_called FROM {sequence}").fetchone()
            following = last + (1 if called else 0)
            expected = manifest["rows"][table]
            say(f"  {table:<20}{expected:>8}{count:>10}{highest:>12}{following:>9}")
            if count != expected:
                problems.append(f"{table}: {count} rows, the backup has {expected}")
            if following <= highest:
                problems.append(f"{table}: the next id {following} is not above the highest id {highest}")
        indexes = dict(conn.execute("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'").fetchall())
        for index, method in (("idx_chunks_embedding", "hnsw"), ("idx_chunks_tsv", "gin")):
            present = f"using {method}" in indexes.get(index, "").lower()
            say(f"  index {index} ({method}): {'present' if present else 'MISSING'}")
            if not present:
                problems.append(f"the index {index} is missing")
        empty = conn.execute("SELECT COUNT(*) FROM document_chunks WHERE chunk_tsv IS NULL").fetchone()[0]
        say(f"  chunks without chunk_tsv: {empty}")
        if empty:
            problems.append(f"{empty} chunk(s) have no chunk_tsv")
        stored = conn.execute("SELECT embedding::text FROM document_chunks ORDER BY chunk_id LIMIT 1").fetchone()
        query = stored[0] if stored else "[" + ",".join(["1"] + ["0"] * 1023) + "]"
        hits = conn.execute("SELECT embedding <=> %(q)s::vector FROM document_chunks "
                            "ORDER BY embedding <=> %(q)s::vector LIMIT 5", {"q": query}).fetchall()
        good = not stored or (bool(hits) and hits[0][0] < 0.001)
        say(f"  vector search: {len(hits)} result(s){'' if good else '   WRONG'}")
        if not good:
            problems.append("the vector search did not find the stored embedding")
        for table in tables:
            conn.execute(f"ANALYZE public.{table}")
        say("  ANALYZE done")
    return problems


# ====================================================================== the files

def _swap_folder(target: Path, source: Path, stamp: str, undo: list) -> Path | None:
    """Rename the current folder to <name>_damaged_<time> and copy the backup's folder into its place."""
    damaged = None
    if target.exists():
        damaged = target.with_name(_free_name(f"{target.name}_damaged_{stamp}",
                                              lambda n: target.with_name(n).exists()))
        target.rename(damaged)
        undo.append((f"move {damaged.name} back to {target}", lambda: damaged.rename(target)))
    # registered before the copy: a half-copied folder is removed again
    undo.append((f"remove the copy in {target}", lambda: shutil.rmtree(target) if target.exists() else None))
    shutil.copytree(source, target)
    say(f"  {target}: restored from the backup" + (f"; the old folder is now {damaged.name}" if damaged else
                                                   " (there was no folder before)"))
    return damaged


# ====================================================================== the command

def _show_plan(folder: Path, manifest: dict, database: str) -> None:
    say(f"Backup to restore : {folder}")
    say(f"Made              : {manifest.get('created_pakistan', '?')}")
    say(f"Target            : database {database} on {settings.pg_host}:{settings.pg_port}")
    say("")
    now = current_counts(database)
    say(f"  {'table':<20}{'in backup':>10}{'in the database now':>22}")
    for table in TABLES:
        say(f"  {table:<20}{manifest['rows'].get(table, '-'):>10}{now[table]:>22}")
    say("")
    say("Plan:")
    say("  1. pause the scheduled backup task")
    say(f"  2. rename {database} to {database}_damaged_<time> (nothing is deleted)")
    say(f"  3. create a new {database} with the same encoding and locale and fill it from the backup")
    for name, target in (("user uploads", settings.user_uploads_dir), ("archives", settings.archive_dir)):
        say(f"  4. {name}: rename {target} to ..._damaged_<time> and copy the backup's folder there")
    say("  5. check the result; if anything fails, put everything back as it is now")
    say("")
    say(f"EVERYTHING ENTERED AFTER {manifest.get('created_pakistan', 'the backup')} WILL NOT BE IN THE NEW DATABASE.")


def _perform(folder: Path, manifest: dict, listing: str, password: str, undo: list) -> dict:
    """Steps d to g. Every change registers how to undo it."""
    database = settings.pg_database
    stamp = datetime.now(PAKISTAN).strftime("%Y%m%d_%H%M")
    with _admin_connect("postgres", password) as admin:
        if not admin.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user").fetchone()[0]:
            raise BackupError(f"{settings.pg_admin_user} is not a PostgreSQL superuser: it cannot create the vector "
                              "extension (set PG_ADMIN_USER)")
        locale = read_locale(admin, database)
        say(f"Current locale: encoding {locale['encoding']}, provider {locale['provider']}, collate {locale['collate']}, "
            f"ctype {locale['ctype']}" + (f", locale {locale['locale']}" if locale["locale"] else ""))
        statement = create_statement(database, settings.pg_user, locale)
        damaged = _free_name(f"{database}_damaged_{stamp}", lambda n: _database_exists(admin, n))

        say(f"Renaming {database} to {damaged} (other connections are ended) ...")
        _rename_database(admin, database, damaged)

        def rename_back():
            with _admin_connect("postgres", password) as again:
                _rename_database(again, damaged, database)
        undo.append((f"rename the database {damaged} back to {database}", rename_back))

        say(f"Creating the new {database} ...")
        admin.execute(statement)

        def drop_new():
            with _admin_connect("postgres", password) as again:
                _drop_database(again, database)
        undo.append((f"drop the new database {database}", drop_new))

    with _admin_connect(database, password) as conn:
        conn.execute("CREATE EXTENSION vector")
    say("Restoring the dump (pg_restore) ...")
    _restore_dump(folder / backup.DUMP_NAME, listing, database, password)
    say("Restoring the files ...")
    folders = {}
    for part, target in (("user_uploads", settings.user_uploads_dir), ("archives", settings.archive_dir)):
        folders[part] = _swap_folder(Path(target), folder / part, stamp, undo)
        expected = manifest["parts"][part]
        if backup._folder_size(Path(target)) != (expected["files"], expected["size_bytes"]):
            raise BackupError(f"the restored folder {target} does not match the manifest")
    say("Checking the new database ...")
    problems = check_restored(database, manifest)
    if problems:
        raise BackupError("the check failed: " + "; ".join(problems))
    return {"database": damaged, "folders": [p for p in folders.values() if p]}


def _roll_back(undo: list, password: str) -> list[str]:
    """Undo the changes, newest first (the administrator password is removed from anything printed). Returns the
    steps that could not be undone."""
    failed = []
    for description, action in reversed(undo):
        try:
            action()
            say(f"  undone: {description}")
        except BaseException as exc:
            say(f"  COULD NOT: {description}: {_without(backup._reason(exc), password)}")
            failed.append(description)
    return failed


def _next_steps(done: dict) -> None:
    psql = Path(settings.pg_bin) / "psql.exe"
    say("")
    say("Damaged copies (kept; nothing was deleted):")
    say(f"  database: {done['database']}")
    for path in done["folders"]:
        say(f"  folder  : {path}")
    say("Next steps:")
    say("  1. Start the app (uvicorn backend.main:app --port 8000, then npm run dev in frontend).")
    say("  2. Log in and check the Status page, an old chat, and one question.")
    say("  3. Take a fresh backup:  python -m backend.ops.backup")
    say("  4. After a few days, when everything is right, delete the damaged copies:")
    say(f'     & "{psql}" -h {settings.pg_host} -p {settings.pg_port} -U {settings.pg_admin_user} -d postgres '
        f'-c "DROP DATABASE {done["database"]}"')
    for path in done["folders"]:
        say(f'     Remove-Item -LiteralPath "{path}" -Recurse -Force')


def restore(name: str) -> int:
    root = Path(settings.backup_dir)
    database = settings.pg_database
    try:
        # a. guards (nothing has changed yet)
        if backend_is_running():
            raise BackupError(f"the application is running ({APP_HEALTH_URL} answers): stop the backend first")
        folder, manifest = choose_backup(name)
        listing = readable_dump_list(folder / backup.DUMP_NAME, backup.tables_of(manifest["rows"]))
        # b. show and confirm
        _show_plan(folder, manifest, database)
        try:
            answer = input(f"Type {CONFIRM_WORD} to continue (anything else stops): ")
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer.strip() != CONFIRM_WORD:
            say("Stopped. Nothing was changed.")
            return 1
    except Exception as exc:
        say(f"RESTORE REFUSED: {backup._reason(exc)}")
        say("Nothing was changed.")
        return 1

    paused = False
    password = ""
    undo: list = []
    try:
        # c. pause the scheduled backup
        try:
            state = _task_state()
            if state is None:
                say(f"Scheduled task '{TASK_NAME}': none found.")
            elif state == "Disabled":
                say(f"Scheduled task '{TASK_NAME}': already disabled (it stays so).")
            elif _task_enable(False):
                paused = True
                say(f"Scheduled task '{TASK_NAME}': paused.")
            else:
                say(f"WARNING: the task '{TASK_NAME}' could not be paused (not allowed). Continuing; do not let it run now.")
        except (OSError, subprocess.SubprocessError) as exc:
            say(f"WARNING: the scheduled task could not be checked ({backup._reason(exc)}). Continuing.")
        # d - g
        try:
            password = getpass.getpass(f"Password of the PostgreSQL administrator '{settings.pg_admin_user}': ")
            done = _perform(folder, manifest, listing, password, undo)
        except BaseException as exc:
            reason = _without(backup._reason(exc), password) or type(exc).__name__
            say("")
            say(f"RESTORE FAILED: {reason}")
            if undo:
                say("Putting everything back as it was ...")
                failed = _roll_back(undo, password)
                say("Everything is back as it was before." if not failed else
                    "NOT everything could be put back: " + "; ".join(failed) + ". Do not start the app; ask for help.")
            else:
                say("Nothing was changed.")
            backup._log(root, f"RESTORE FAILED  {folder.name}  {reason}")
            return 1
    finally:
        password = ""
        if paused:
            say(f"Scheduled task '{TASK_NAME}': " + ("enabled again." if _task_enable(True) else
                "COULD NOT BE ENABLED AGAIN. Enable it by hand: Enable-ScheduledTask -TaskName \"" + TASK_NAME + '"'))
    say("")
    say(f"RESTORE OK: {database} and the files are as in the backup {folder.name} "
        f"({manifest.get('created_pakistan', '?')}).")
    _next_steps(done)
    backup._log(root, f"RESTORE OK  {folder.name}  damaged database kept as {done['database']}")
    return 0


def _without(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text
