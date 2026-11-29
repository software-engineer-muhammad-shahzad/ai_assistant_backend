"""TEST HELPER: create chats and audit rows dated in past months, for the archive tests and the screen tests (frontend/e2e).

It works on a TEST database only: make() refuses unless the application is connected to a database whose name starts
with "test_", so it can never write into the real database.

Chat titles start with "[TEST]" and the audit rows have "test": true in their details. The months used are the ones
that are "ready to archive" right now (older than the keep period), starting with the newest ready month.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta

from backend.core.config import settings
from backend.features.archives import files, service
from backend.features.users import service as users
from backend.storage import storage
from backend.storage.postgres.connection import transaction

QUESTIONS = [
    ("What is the hierarchy of controls?", "The hierarchy of controls ranks ways to reduce risk: eliminate, substitute, engineer, administer, PPE."),
    ("What PPE is needed for confined space entry?", "Gas detector, harness with a lifeline, and respiratory protection as the permit states."),
    ("Who signs a near miss report?", "The supervisor signs it and sends it to the safety officer within 24 hours."),
    ("How often must forklifts be inspected?", "Before every shift, with a full inspection every month."),
    ("نیر مس رپورٹ کون سائن کرتا ہے؟", "نیر مس رپورٹ سپروائزر سائن کرتا ہے۔"),
]
EXTRA_ACTIONS = [("LOGIN", None, None), ("LOGOUT", None, None), ("DOC_UPLOAD", "DOCUMENT", "99"), ("SPEECH_TRANSCRIBE", None, None)]


def require_test_database() -> None:
    """Raise unless the application's database is a test database. The setting is checked first (so the real database is
    not even opened), then the connection itself."""
    name = settings.pg_database
    if name.startswith("test_"):
        with transaction() as conn:
            name = conn.execute("SELECT current_database()").fetchone()[0]
    if not name.startswith("test_"):
        raise RuntimeError(f"Test data is only written into a test_ database, not into '{name}'.")


def make(months: int = 3, chats_per_user: int = 4, events: int = 30, user_numbers: list[str] | None = None,
         seed: int = 7) -> dict:
    """Create the test rows. Returns what was made, per month."""
    require_test_database()
    rng = random.Random(seed)
    items, _ = users.list_users(status="active", page=1, page_size=100)
    people = [u for u in items if not user_numbers or u["username"] in user_numbers] if user_numbers else items[:3]
    if not people:
        raise RuntimeError("There is no active user to create test data for. Create a user first.")
    made = {}
    latest = {"chats": files.add_months(service.first_kept_month("chats"), -1),
              "audit": files.add_months(service.first_kept_month("audit"), -1)}
    for kind_months in range(months):
        for kind in ("chats", "audit"):
            month = files.add_months(latest[kind], -kind_months)
            start, end = files.month_bounds(month)
            span = int((end - start).total_seconds()) - 3600

            def moment() -> datetime:
                return start + timedelta(seconds=rng.randrange(60, span))

            if kind == "chats":
                question_ids: list[tuple] = []
                for person in people:
                    for n in range(chats_per_user):
                        when = moment()
                        question, answer = QUESTIONS[(n + len(person["username"])) % len(QUESTIONS)]
                        title = f"[TEST] {month} chat {n + 1}: {question}"[:200]
                        sid = storage().chats.create_session(person["user_id"], title, when)
                        qid = storage().chats.add_message(sid, "user", question, when, search_query=None if question[0].isascii() else "who signs a near miss report")
                        storage().chats.add_message(
                            sid, "assistant", answer, when + timedelta(seconds=40),
                            used_sources=[{"doc_id": 1, "chunk_id": 1, "file_name": "safety-manual.pdf", "page_number": 3 + n}],
                            other_sources=[], followups=["Who must be told next?", "Where is the form kept?"],
                            answer_found=True, model="test-data")
                        question_ids.append((person, sid, qid, when, question))
                made[("chats", month)] = len(question_ids)
                latest[f"ids-{month}"] = question_ids
            else:
                ids = latest.get(f"ids-{month}", [])
                count = 0
                for person, sid, qid, when, question in ids:              # one CHAT_QUESTION event per question (a reference only)
                    _write(person, when, "CHAT_QUESTION", "CHAT", None,
                           {"test": True, "session_id": sid, "message_id": qid, "question_length": len(question),
                            "source_count": 1, "response_ms": rng.randrange(900, 9000)})
                    count += 1
                for _ in range(events):
                    person = rng.choice(people)
                    action, target, target_id = rng.choice(EXTRA_ACTIONS)
                    _write(person, moment(), action, target, target_id, {"test": True})
                    count += 1
                made[("audit", month)] = count
    return made


def _write(person: dict, when: datetime, action: str, target_type, target_id, details: dict) -> None:
    storage().audit.write({"event_time": when, "user_id": person["user_id"], "username": person["username"],
                           "user_role": person["role"], "action": action, "target_type": target_type,
                           "target_id": target_id, "success": True, "details": json.dumps(details),
                           "ip_address": "127.0.0.1", "user_agent": "test data"})
