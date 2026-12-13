"""The backup tool (backend/ops/backup.py). Everything runs against the throwaway test server and temporary folders."""
from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psycopg
import pytest

import pg_support
from backend.core.config import settings
from backend.ops import backup, restore

PASSWORD = "S3cret-Backup-Pw-9x71"
RUNNING_CHECK = restore.backend_is_running


@pytest.fixture
def root(tmp_path) -> Path:
    """The temporary BACKUP_DIR of the test (conftest pins it: the real D:\\safety_backups is never touched)."""
    folder = Path(settings.backup_dir)
    assert tmp_path in folder.parents
    folder.mkdir()
    return folder


@pytest.fixture
def data(make_user, index_text):
    """A little data: a user, an indexed document, an archive file and an uploaded file."""
    make_user("e1001")
    index_text("a.txt", "Ladders must be inspected before every use. حفاظتی ہیلمٹ ضروری ہے۔ " * 10)
    for folder, name in ((settings.archive_dir, "chats/2026-09.jsonl.gz"), (settings.user_uploads_dir, "e1001/note.txt")):
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"content of " + name.encode())


def fake_backup(root: Path, name: str, app: str = backup.APP_NAME) -> Path:
    folder = root / name
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({"app": app, "rows": {}}), encoding="utf-8")
    (folder / "safety_ai.dump").write_bytes(b"dump")
    return folder


def everything(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*")}


def fail_pg_dump(monkeypatch, message: str):
    """pg_dump itself fails (its version still answers); the message is what it would print."""
    real = backup._run

    def run(arguments, environment, timeout=60):
        if Path(arguments[0]).stem == "pg_dump" and "--version" not in arguments:
            return subprocess.CompletedProcess(arguments, 1, "", message)
        return real(arguments, environment)
    monkeypatch.setattr(backup, "_run", run)


# ------------------------------------------------------------------ a real backup of the test database

def test_a_backup_holds_the_dump_the_files_and_a_manifest_and_restores(root, data, db, capsys):
    assert backup.main([]) == 0, capsys.readouterr().out
    [folder] = backup.backups(root)
    manifest = backup.read_manifest(folder)
    assert (folder / "safety_ai.dump").stat().st_size == manifest["dump"]["size_bytes"] > 0
    assert manifest["rows"] == {table: db.count(table) for table in backup.TABLES} and manifest["rows"]["app_users"] == 1
    assert (folder / "archives/chats/2026-09.jsonl.gz").read_bytes() == b"content of chats/2026-09.jsonl.gz"
    assert (folder / "user_uploads/e1001/note.txt").is_file()
    assert manifest["parts"]["archives"]["files"] == 1 and manifest["parts"]["user_uploads"]["files"] == 1
    assert manifest["created_utc"].endswith("Z") and manifest["created_pakistan"].endswith("+05:00")
    assert manifest["database"]["size_bytes"] > 0 and "19" in manifest["pg_dump_version"]
    assert set(manifest["git"]) == {"root", "backend"}
    assert " OK " in (root / "backup.log").read_text(encoding="utf-8") and not list(root.glob("*.incomplete"))
    assert backup.main(["--list"]) == 0 and folder.name in capsys.readouterr().out

    assert backup.main(["--test-restore"]) == 0, capsys.readouterr().out
    output = capsys.readouterr().out
    assert "TEST RESTORE OK" in output and "DIFFERENT" not in output and "restore_check dropped" in output


def test_a_test_restore_notices_a_difference(root, data, capsys):
    assert backup.main([]) == 0
    [folder] = backup.backups(root)
    manifest = backup.read_manifest(folder)
    manifest["rows"]["documents"] += 1
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert backup.main(["--test-restore", str(folder)]) == 1
    assert "documents: 1 rows, the manifest says 2" in capsys.readouterr().out


def test_missing_data_folders_give_empty_parts(root):
    assert backup.main([]) == 0
    [folder] = backup.backups(root)
    assert (folder / "archives").is_dir() and backup.read_manifest(folder)["parts"]["archives"]["source_exists"] is False


# ------------------------------------------------------------------ retention and failures

def test_retention_keeps_exactly_backup_keep_and_deletes_only_backup_folders(root, data, monkeypatch):
    monkeypatch.setattr(settings, "backup_keep", 3)
    for day in range(1, 6):
        fake_backup(root, f"2026-01-0{day}_1330")
    # none of these is a backup of this application: they must survive
    (root / "my notes").mkdir()
    (root / "2025-01-01_0000").mkdir()                                   # the right name, but no manifest
    fake_backup(root, "2025-01-02_0000", app="something else")
    fake_backup(root, "2025-01-03_0000.incomplete")
    fake_backup(root, "copy of 2025")
    (root / "readme.txt").write_text("keep me", encoding="utf-8")
    others = {p.name for p in root.iterdir()} - {f"2026-01-0{day}_1330" for day in range(1, 6)}

    assert backup.main([]) == 0
    kept = [p.name for p in backup.backups(root)]
    assert len(kept) == 3 and kept[:2] == ["2026-01-04_1330", "2026-01-05_1330"] and kept[2] > "2026-01-05_1330"
    assert {p.name for p in root.iterdir()} == others | set(kept) | {"backup.log"}


def test_the_new_backup_is_kept_even_when_older_ones_have_later_names(root):
    for name in ("2099-01-01_0000", "2099-01-02_0000"):
        fake_backup(root, name)
    newest = fake_backup(root, "2026-01-01_0000")
    assert backup.apply_retention(root, 1, newest) == ["2099-01-01_0000", "2099-01-02_0000"]
    assert backup.backups(root) == [newest]


def test_a_failed_dump_deletes_nothing_old(root, data, monkeypatch, capsys):
    monkeypatch.setattr(settings, "backup_keep", 1)
    for name in ("2026-01-01_1330", "2026-01-02_1330"):
        fake_backup(root, name)
    before = everything(root)
    fail_pg_dump(monkeypatch, "pg_dump: error: connection to server failed")
    assert backup.main([]) == 1
    output = capsys.readouterr().out
    assert "BACKUP FAILED: pg_dump failed (exit code 1): pg_dump: error: connection to server failed" in output
    assert before <= everything(root)                                     # every old file is still there
    assert [p.name for p in backup.backups(root)] == ["2026-01-01_1330", "2026-01-02_1330"]
    assert len(list(root.glob("*.incomplete"))) == 1
    assert "FAILED" in (root / "backup.log").read_text(encoding="utf-8")


def test_an_unreadable_dump_fails_the_run(root, monkeypatch, capsys):
    real = backup._run

    def run(arguments, environment, timeout=60):
        if "--list" in arguments:
            return subprocess.CompletedProcess(arguments, 1, "", "pg_restore: error: input file is too short")
        return real(arguments, environment)
    monkeypatch.setattr(backup, "_run", run)
    assert backup.main([]) == 1 and backup.backups(root) == []
    assert "pg_restore failed" in capsys.readouterr().out


def test_another_major_version_of_pg_dump_is_refused(root, monkeypatch, capsys):
    monkeypatch.setattr(backup, "_run", lambda arguments, environment, timeout=60:
                        subprocess.CompletedProcess(arguments, 0, "pg_dump (PostgreSQL) 18.4\n", ""))
    assert backup.main([]) == 1 and "major version 19 is needed" in capsys.readouterr().out


def test_a_backup_folder_inside_the_project_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(settings, "backup_dir", str(backup.PROJECT_DIR / "backups"))
    monkeypatch.setattr(backup, "_log", lambda *a: None)
    assert backup.main([]) == 1 and "outside the project" in capsys.readouterr().out
    assert not (backup.PROJECT_DIR / "backups").exists()


# ------------------------------------------------------------------ secrets

def test_the_password_never_appears_in_output_log_or_manifest(root, data, monkeypatch, capsys):
    monkeypatch.setattr(settings, "pg_password", PASSWORD)                # the test server accepts any password
    seen = []
    real = backup._run

    def run(arguments, environment, timeout=60):
        seen.append((arguments, environment.get("PGPASSWORD")))
        return real(arguments, environment)
    monkeypatch.setattr(backup, "_run", run)
    assert backup.main([]) == 0
    assert backup.main(["--list"]) == 0
    # the password reaches pg_dump only through its environment
    assert all(PASSWORD not in " ".join(arguments) for arguments, _ in seen)
    dumps = [pw for arguments, pw in seen if Path(arguments[0]).stem == "pg_dump" and "-Fc" in arguments]
    assert dumps == [PASSWORD] and all(pw is None for arguments, pw in seen if "-Fc" not in arguments)

    fail_pg_dump(monkeypatch, f"pg_dump: error: password={PASSWORD} was rejected")
    assert backup.main([]) == 1
    output = capsys.readouterr().out
    assert PASSWORD not in output and "***" in output
    for path in root.rglob("*"):
        if path.is_file():
            assert PASSWORD.encode() not in path.read_bytes(), path.name


# ------------------------------------------------------------------ the test restore only uses the test server

@pytest.mark.parametrize("port", [5432, 1, 55433])
def test_a_test_restore_refuses_every_port_but_the_test_servers(root, port, capsys):
    fake_backup(root, "2026-01-01_1330")
    assert backup.test_restore(port=port) == 1
    assert "TEST RESTORE FAILED" in capsys.readouterr().out


def test_a_test_restore_refuses_the_real_port_even_as_the_test_port(root, monkeypatch, capsys):
    fake_backup(root, "2026-01-01_1330")
    started = []
    monkeypatch.setattr(backup, "_server", lambda *a: started.append(a))
    monkeypatch.setattr(backup, "_connect", lambda *a: pytest.fail("the test restore tried to connect"))
    monkeypatch.setenv("PG_TEST_PORT", "5432")
    assert backup.main(["--test-restore"]) == 1
    assert "port 5432" in capsys.readouterr().out and started == []


# ================================================================== --restore (on a database of its own, test server)

TARGET = "test_restore_target"
ADMIN_PASSWORD = "Adm1n-Restore-Secret-4482"              # the test server accepts any password


class Task:
    """Stands in for the Windows scheduled task: no test touches the real one."""

    def __init__(self):
        self.state, self.allowed, self.changes = "Ready", True, []

    def get(self):
        return self.state

    def set(self, enabled: bool) -> bool:
        if not self.allowed:
            return False
        self.changes.append(enabled)
        self.state = "Ready" if enabled else "Disabled"
        return True


def server(database="postgres", user="postgres"):
    return pg_support.connect(settings.pg_port, database, user)


def databases() -> list[str]:
    with server() as conn:
        return [r[0] for r in conn.execute("SELECT datname FROM pg_database WHERE datname LIKE %s ORDER BY 1",
                                           (TARGET + "%",)).fetchall()]


def counts(database: str) -> dict:
    with server(database) as conn:
        return {t: conn.execute(f"SELECT COUNT(*) FROM public.{t}").fetchone()[0] for t in backup.TABLES}


def tree(folder) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(Path(folder).rglob("*")) if p.is_file()}


@pytest.fixture
def target(pg_server, monkeypatch):
    """A database of its own to restore over (the session's test database stays untouched), a stand-in for the
    scheduled task, no backend answering, and the administrator password typed in."""
    from backend.storage.postgres import connection
    drop = lambda: [server().execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)') for name in databases()]
    drop()
    monkeypatch.setattr(pg_support, "DATABASE", TARGET)
    pg_support.create_test_database(pg_server)
    monkeypatch.setattr(settings, "pg_database", TARGET)
    connection.close_pool()
    task = Task()
    monkeypatch.setattr(restore, "_task_state", task.get)
    monkeypatch.setattr(restore, "_task_enable", task.set)
    monkeypatch.setattr(restore, "backend_is_running", lambda: False)
    asked = []
    monkeypatch.setattr(restore.getpass, "getpass", lambda prompt="": asked.append(prompt) or ADMIN_PASSWORD)
    answers = ["RESTORE"]

    def type_in(prompt=""):
        print(prompt + answers[0])
        return answers[0]
    monkeypatch.setattr("builtins.input", type_in)
    yield type("Target", (), {"task": task, "asked": asked, "answers": answers})
    connection.close_pool()
    drop()


@pytest.fixture
def damaged(target, data, root, capsys):
    """A good backup, then damage: rows deleted, a wrong row added, the files changed."""
    assert backup.main([]) == 0, capsys.readouterr().out
    capsys.readouterr()
    [folder] = backup.backups(root)
    good = {"rows": counts(TARGET), "uploads": tree(settings.user_uploads_dir), "archives": tree(settings.archive_dir)}
    with server(TARGET) as conn:
        conn.execute("DELETE FROM document_chunks")
        conn.execute("INSERT INTO departments (name) VALUES ('Wrong')")
    (Path(settings.user_uploads_dir) / "e1001" / "note.txt").write_bytes(b"overwritten by mistake")
    (Path(settings.user_uploads_dir) / "junk.txt").write_bytes(b"junk")
    bad = {"rows": counts(TARGET), "uploads": tree(settings.user_uploads_dir), "archives": tree(settings.archive_dir)}
    assert good != bad
    target.folder, target.good, target.bad = folder, good, bad
    return target


def unchanged(state) -> None:
    """Everything is exactly as it was before the restore was started."""
    assert databases() == [TARGET]
    assert counts(TARGET) == state.bad["rows"]
    assert tree(settings.user_uploads_dir) == state.bad["uploads"] and tree(settings.archive_dir) == state.bad["archives"]
    for folder in (Path(settings.user_uploads_dir), Path(settings.archive_dir)):
        assert not list(folder.parent.glob(folder.name + "_damaged_*"))
    with server(TARGET, "safety_app") as conn:                        # the application can connect to it
        assert conn.execute("SELECT 1").fetchone() == (1,)


def test_a_full_restore_replaces_the_database_and_files_and_keeps_the_damaged_copies(damaged, db, capsys):
    assert backup.main(["--restore", "latest"]) == 0, capsys.readouterr().out
    output = capsys.readouterr().out
    assert "RESTORE OK" in output and "ANALYZE done" in output and "WRONG" not in output
    names = databases()
    assert len(names) == 2 and names[0] == TARGET and names[1].startswith(TARGET + "_damaged_")
    assert counts(TARGET) == damaged.good["rows"] == backup.read_manifest(damaged.folder)["rows"]
    assert counts(names[1]) == damaged.bad["rows"]                     # nothing of the damaged database is lost
    assert tree(settings.user_uploads_dir) == damaged.good["uploads"]
    assert tree(settings.archive_dir) == damaged.good["archives"]
    [kept] = list(Path(settings.user_uploads_dir).parent.glob(Path(settings.user_uploads_dir).name + "_damaged_*"))
    assert tree(kept) == damaged.bad["uploads"]
    with server(TARGET) as conn:
        owners = {r[0] for r in conn.execute("SELECT tableowner FROM pg_tables WHERE schemaname = 'public'").fetchall()}
        locale = "SELECT datlocprovider, datlocale, datcollate FROM pg_database WHERE datname = %s"
        assert owners == {"safety_app"}
        assert conn.execute(locale, (TARGET,)).fetchone() == conn.execute(locale, (names[1],)).fetchone()
        assert conn.execute("SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = %s",
                            (TARGET,)).fetchone()[0] == "safety_app"
    with server(TARGET, "safety_app") as conn:                         # the owner can write, ids do not clash
        conn.execute("INSERT INTO departments (name) VALUES ('After the restore')")
    assert damaged.task.changes == [False, True] and len(damaged.asked) == 1
    assert "DROP DATABASE " + names[1] in output and "Remove-Item" in output
    assert "RESTORE OK" in (Path(settings.backup_dir) / "backup.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("answer", ["", "restore", "yes", "RESTORE please"])
def test_anything_but_restore_changes_nothing(damaged, capsys, answer):
    damaged.answers[0] = answer
    assert backup.main(["--restore", "latest"]) == 1
    assert "Stopped. Nothing was changed." in capsys.readouterr().out
    unchanged(damaged)
    assert damaged.asked == [] and damaged.task.changes == []


def test_a_failing_pg_restore_puts_everything_back(damaged, monkeypatch, capsys):
    real = backup._run

    def run(arguments, environment, timeout=60):
        if Path(arguments[0]).stem == "pg_restore" and "-d" in arguments:
            return subprocess.CompletedProcess(arguments, 1, "", "pg_restore: error: simulated failure")
        return real(arguments, environment)
    monkeypatch.setattr(backup, "_run", run)
    assert backup.main(["--restore", damaged.folder.name]) == 1
    output = capsys.readouterr().out
    assert "RESTORE FAILED: pg_restore failed" in output and "Everything is back as it was before." in output
    unchanged(damaged)
    assert damaged.task.changes == [False, True]                       # the task is enabled again after a failure
    assert "RESTORE FAILED" in (Path(settings.backup_dir) / "backup.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("step", ["copy the archives", "check"])
def test_a_failure_after_the_files_were_swapped_puts_everything_back(damaged, monkeypatch, capsys, step):
    if step == "check":
        monkeypatch.setattr(restore, "check_restored", lambda *a: ["simulated: a count is wrong"])
    else:
        real = restore.shutil.copytree

        def copytree(source, destination, *a, **k):
            if Path(source).name == "archives":
                Path(destination).mkdir()
                (Path(destination) / "half.txt").write_bytes(b"half copied")
                raise OSError("simulated: the disk is full")
            return real(source, destination, *a, **k)
        monkeypatch.setattr(restore.shutil, "copytree", copytree)
    assert backup.main(["--restore", "latest"]) == 1
    assert "Everything is back as it was before." in capsys.readouterr().out
    unchanged(damaged)


def test_interrupting_the_restore_puts_everything_back(damaged, monkeypatch, capsys):
    monkeypatch.setattr(restore, "check_restored", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert backup.main(["--restore", "latest"]) == 1
    assert "Everything is back as it was before." in capsys.readouterr().out
    unchanged(damaged)


def test_a_task_that_may_not_be_paused_gives_a_warning_and_the_restore_continues(damaged, capsys):
    damaged.task.allowed = False
    assert backup.main(["--restore", "latest"]) == 0
    assert "could not be paused" in capsys.readouterr().out and damaged.task.changes == []


def test_a_task_that_was_disabled_stays_disabled(damaged, capsys):
    damaged.task.state = "Disabled"
    assert backup.main(["--restore", "latest"]) == 0
    assert damaged.task.changes == [] and damaged.task.state == "Disabled"


def test_a_restore_is_refused_while_the_backend_answers(damaged, monkeypatch, capsys):
    class StandIn(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    real = RUNNING_CHECK
    web = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)                # any free port, not the real 8000
    threading.Thread(target=web.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(restore, "backend_is_running", real)
        monkeypatch.setattr(restore, "APP_HEALTH_URL", f"http://127.0.0.1:{web.server_address[1]}/api/health")
        assert backup.main(["--restore", "latest"]) == 1
        assert "RESTORE REFUSED: the application is running" in capsys.readouterr().out
    finally:
        web.shutdown()
        web.server_close()
    unchanged(damaged)
    assert damaged.task.changes == [] and damaged.asked == []


def test_incomplete_unknown_and_altered_backups_are_refused(damaged, root, capsys):
    unfinished = fake_backup(root, "2099-01-01_0000.incomplete")
    for name, reason in ((unfinished.name, "not complete"), ("2001-01-01_0000", "no backup folder"),
                         ("..\\somewhere", "not the name of a backup folder")):
        assert backup.main(["--restore", name]) == 1
        assert reason in capsys.readouterr().out, name
    (damaged.folder / "user_uploads" / "extra.txt").write_bytes(b"added later")
    assert backup.main(["--restore", "latest"]) == 1                    # "latest" skips the unfinished folder
    assert "does not match its manifest" in capsys.readouterr().out
    unchanged(damaged)
    assert damaged.asked == []


def test_an_unreadable_dump_is_refused_before_anything_is_changed(damaged, capsys):
    (damaged.folder / "safety_ai.dump").write_bytes(b"not a dump")
    assert backup.main(["--restore", "latest"]) == 1
    assert "RESTORE REFUSED: pg_restore failed" in capsys.readouterr().out
    unchanged(damaged)


def test_the_administrator_password_never_appears(damaged, monkeypatch, capsys):
    seen = []
    real = backup._run

    def run(arguments, environment, timeout=60):
        seen.append((arguments, environment.get("PGPASSWORD")))
        if Path(arguments[0]).stem == "pg_restore" and "-d" in arguments and len(seen) < 3:
            return subprocess.CompletedProcess(arguments, 1, "", f"pg_restore: error: password {ADMIN_PASSWORD} refused")
        return real(arguments, environment)
    monkeypatch.setattr(backup, "_run", run)
    assert backup.main(["--restore", "latest"]) == 1                    # a failure whose message holds the password
    failed = capsys.readouterr().out
    assert "RESTORE FAILED" in failed and "***" in failed and ADMIN_PASSWORD not in failed
    assert backup.main(["--restore", "latest"]) == 0                    # and a success
    assert ADMIN_PASSWORD not in capsys.readouterr().out
    assert all(ADMIN_PASSWORD not in " ".join(arguments) for arguments, _ in seen)
    restoring = [pw for arguments, pw in seen if "-d" in arguments]
    assert restoring and set(restoring) == {ADMIN_PASSWORD}             # only through PGPASSWORD
    for path in Path(settings.backup_dir).rglob("*"):
        if path.is_file():
            assert ADMIN_PASSWORD.encode() not in path.read_bytes(), path.name


def test_the_new_database_is_created_like_the_old_one():
    text = lambda locale: restore.create_statement("safety_ai", "safety_app", locale).as_string(None)
    windows = text({"encoding": "UTF8", "provider": "c", "collate": "English_Pakistan.1252",
                    "ctype": "English_Pakistan.1252", "locale": None, "icu_rules": None})
    assert "LOCALE_PROVIDER libc" in windows and windows.count("English_Pakistan.1252") == 2 and "ENCODING 'UTF8'" in windows
    assert 'OWNER "safety_app"' in windows and "ICU_LOCALE" not in windows
    icu = text({"encoding": "UTF8", "provider": "i", "collate": "C", "ctype": "C", "locale": "en-US", "icu_rules": None})
    assert "LOCALE_PROVIDER icu" in icu and "ICU_LOCALE 'en-US'" in icu


# ------------------------------------------------------------------ a database without the newer tables

def test_a_database_without_a_newer_table_still_backs_up_and_restores(root, data, db, capsys):
    """Before 14_feedback.sql is run (and for backups made before it existed) the table is simply not there."""
    with psycopg.connect(host=settings.pg_host, port=settings.pg_port, dbname=settings.pg_database, user=settings.pg_user,
                         password=settings.pg_password or None, autocommit=True) as conn:
        definition = (Path(__file__).resolve().parents[1] / "sql" / "postgres" / "14_feedback.sql").read_text("utf-8")
        conn.execute("DROP TABLE answer_feedback")
        try:
            assert backup.main([]) == 0, capsys.readouterr().out
            [folder] = backup.backups(root)
            rows = backup.read_manifest(folder)["rows"]
            assert "answer_feedback" not in rows and set(rows) == set(backup.tables_of(rows))
            assert backup.main(["--test-restore", str(folder)]) == 0, capsys.readouterr().out
            assert restore.choose_backup("latest")[0] == folder
        finally:
            conn.execute(definition)                        # the other tests need the table again
