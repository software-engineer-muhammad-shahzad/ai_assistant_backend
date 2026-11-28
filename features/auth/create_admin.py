"""Create the first administrator.

Run from D:\\ai_assitant:
    python -m backend.features.auth.create_admin
    python -m backend.features.auth.create_admin <employee_no>      (skips the first question)

It asks for first name, last name, employee number (the login name), department
(created if it does not exist yet), designation and the password (typed without
showing it). The new admin must change the password at the first login.
Works only for a NEW employee number (it never changes an existing user).
"""
from __future__ import annotations

import getpass
import sys

from backend.features.auth import passwords
from backend.features.departments import service as dept_service
from backend.features.users import service as user_service


def ask(label: str, preset: str | None = None) -> str:
    if preset:
        print(f"{label}: {preset}")
        return preset.strip()
    while True:
        value = input(f"{label}: ").strip()
        if value:
            return value
        print("  This cannot be empty.")


def main(argv: list[str]) -> int:
    first = ask("First name")
    last = ask("Last name")
    employee_no = user_service.normalize_username(ask("Employee number (login name)", argv[1] if len(argv) > 1 else None))
    if not user_service.EMPLOYEE_NO_RE.match(employee_no):
        print("Employee number: 3-50 characters; letters, numbers and . _ @ - only.")
        return 2
    department_name = ask("Department")
    designation = ask("Designation")

    password = getpass.getpass("Password (temporary): ")
    problem = passwords.check_rules(password, employee_no)
    if problem:
        print(problem)
        return 1
    if getpass.getpass("Repeat password: ") != password:
        print("The two passwords are not the same.")
        return 1

    try:
        department = dept_service.find_department_by_name(department_name)
        if department is None:
            department = dept_service.create_department(department_name)
            print(f"Department '{department['name']}' created.")
        elif not department["is_active"]:
            print(f"The department '{department['name']}' exists but is not active.")
            return 1
        user = user_service.create_user(employee_no, first, last, department["department_id"], designation,
                                 passwords.hash_password(password), "ADMIN", must_change_password=True)
    except user_service.DuplicateUser:
        print(f"The employee number '{employee_no}' already exists. Nothing was changed.")
        return 1
    except Exception as exc:
        print(f"Could not create the admin: {exc}\n(Did you run backend/sql/05_users_reset.sql?)")
        return 1
    print(f"Admin '{user.employee_no}' created (id {user.user_id}). "
          "Log in; you will be asked to change the password first.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
