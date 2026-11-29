"""The backup tool (backend/ops/backup.py). Everything runs against the throwaway test server and temporary folders."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from backend.core.config import settings
from backend.ops import backup

PASSWORD = "S3cret-Backup-Pw-9x71"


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
