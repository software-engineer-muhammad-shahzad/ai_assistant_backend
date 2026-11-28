"""Password hashing (Argon2) and password rules. Plain passwords are never stored or logged."""
from __future__ import annotations

import re
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

MIN_LENGTH = 10
MAX_LENGTH = 128

_hasher = PasswordHasher()
# Used to spend the same time when the username does not exist (no user guessing by timing).
_DUMMY_HASH = _hasher.hash("not-a-real-password-0000")


def check_rules(password: str, username: str | None = None) -> str | None:
    """Return a message when the password is not allowed, else None."""
    if len(password) < MIN_LENGTH:
        return f"The password must have at least {MIN_LENGTH} characters."
    if len(password) > MAX_LENGTH:
        return f"The password must have at most {MAX_LENGTH} characters."
    if not re.search(r"[^\W\d_]", password):
        return "The password must contain letters."
    if not re.search(r"\d", password):
        return "The password must contain numbers."
    if username and password.lower() == username.lower():
        return "The password must not be the same as the username."
    return None


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    """True when the password matches. With no hash, still does the work and returns False."""
    try:
        return _hasher.verify(password_hash or _DUMMY_HASH, password) and password_hash is not None
    except (VerificationError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    return _hasher.check_needs_rehash(password_hash)


def generate_password() -> str:
    """A random password that satisfies the rules (for admin password resets)."""
    return f"{secrets.token_urlsafe(9)}-{secrets.randbelow(900) + 100}a"
