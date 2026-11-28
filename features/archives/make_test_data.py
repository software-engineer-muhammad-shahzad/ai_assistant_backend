"""TEST ONLY: create chats and audit rows dated in past months, to try the archive flow on a laptop.

Run from D:\ai_assitant:
    python -m backend.features.archives.make_test_data                      (3 old months, all active users, max 3)
    python -m backend.features.archives.make_test_data --months 4 --chats 6 --events 40
    python -m backend.features.archives.make_test_data --user e1001 --user e1002

It writes into the real database tables, with these marks so that nothing is mistaken for real data:
chat titles start with "[TEST]" and the audit rows have "test": true in their details. The months used are the ones
that are "ready to archive" right now (older than the keep period), starting with the newest ready month. The test
rows leave the database the normal way: Archive now -> verified -> Delete from database (Archives page).
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta

from backend.features.archives import files, service
from backend.features.users import service as users
from backend.storage import storage

QUESTIONS = [
    ("What is the hierarchy of controls?", "The hierarchy of controls ranks ways to reduce risk: eliminate, substitute, engineer, administer, PPE."),
    ("What PPE is needed for confined space entry?", "Gas detector, harness with a lifeline, and respiratory protection as the permit states."),
    ("Who signs a near miss report?", "The supervisor signs it and sends it to the safety officer within 24 hours."),
    ("How often must forklifts be inspected?", "Before every shift, with a full inspection every month."),
    ("نیر مس رپورٹ کون سائن کرتا ہے؟", "نیر مس رپورٹ سپروائزر سائن کرتا ہے۔"),
]
EXTRA_ACTIONS = [("LOGIN", None, None), ("LOGOUT", None, None), ("DOC_UPLOAD", "DOCUMENT", "99"), ("SPEECH_TRANSCRIBE", None, None)]


def make(months: int = 3, chats_per_user: int = 4, events: int = 30, user_numbers: list[str] | None = None,
         seed: int = 7) -> dict:
    """Create the test rows. Returns what was made, per month."""
    rng = random.Random(seed)
    items, _ = users.list_users(status="active", page=1, page_size=100)
    people = [u for u in items if not user_numbers or u["username"] in user_numbers] if user_numbers else items[:3]
    if not people:
        raise SystemExit("There is no active user to create test data for. Create a user first.")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--months", type=int, default=3, help="how many old months to fill (default 3)")
    parser.add_argument("--chats", type=int, default=4, help="chats per user per month (default 4)")
    parser.add_argument("--events", type=int, default=30, help="extra audit events per month (default 30)")
    parser.add_argument("--user", action="append", help="employee number to use (can be repeated); default: up to 3 active users")
    args = parser.parse_args()
    if not 1 <= args.months <= 24:
        raise SystemExit("--months must be between 1 and 24.")
    made = make(args.months, args.chats, args.events, args.user)
    print("Test data created (chats = chats, audit = activity records):")
    for (kind, month), count in sorted(made.items(), reverse=True):
        print(f"  {month}  {kind:<6} {count}")
    print("Open the Archives page (admin menu) and try the flow.")


if __name__ == "__main__":
    main()
