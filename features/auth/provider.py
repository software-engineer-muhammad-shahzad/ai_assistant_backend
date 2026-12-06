"""Where passwords are checked.

The routes only use the AuthProvider interface (`get_provider()`), so an Active
Directory / LDAP provider can be added later without changing any route:

    class LdapAuthProvider(AuthProvider):
        def authenticate(self, username, password): ...   # bind to AD, then load the app_users row
        supports_password_change = False

and `get_provider()` returns it when e.g. AUTH_PROVIDER=ldap. The app_users table
stays the place for roles, "is active" and the profile in both cases.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from backend.core.timeutil import utcnow
from backend.features.auth import passwords
from backend.features.auth.errors import AuthError
from backend.features.users import service as user_service
from backend.features.users.models import User


class AuthProvider(ABC):
    # False for providers whose passwords live elsewhere (the routes then refuse
    # change-password / reset-password).
    supports_password_change: bool = True

    @abstractmethod
    def authenticate(self, username: str, password: str) -> User:
        """Return the user when the login is right; raise AuthError otherwise."""


class LocalAuthProvider(AuthProvider):
    """Passwords are Argon2 hashes in the app_users table."""

    def authenticate(self, username: str, password: str) -> User:
        attempted = user_service.normalize_username(username)
        found = user_service.get_with_hash(attempted)
        if found is None:
            passwords.verify_password(None, password)  # same time as a real check
            raise AuthError("Wrong employee number or password.", username=attempted)
        user, password_hash = found
        who = {"user_id": user.user_id, "username": user.username}

        if user.is_locked:
            minutes = int((user.locked_until - utcnow()).total_seconds() // 60) + 1
            raise AuthError(
                f"Too many failed logins. The account is locked; try again in about {minutes} minute(s).",
                status=423, code="locked", **who,
            )

        if not passwords.verify_password(password_hash, password):
            if user_service.record_failure(user.user_id):
                raise AuthError(
                    f"Too many failed logins. The account is locked for {user_service.LOCK_MINUTES} minutes.",
                    status=423, code="locked_now", **who,
                )
            raise AuthError("Wrong employee number or password.", **who)

        # Only reached with the right password, so saying more is safe.
        if not user.is_active:
            raise AuthError("This account is deactivated. Ask an administrator.", 403, "disabled", **who)
        if user.is_expired:
            raise AuthError("This account has expired. Ask an administrator.", 403, "expired", **who)

        if passwords.needs_rehash(password_hash):
            user_service.replace_hash(user.user_id, passwords.hash_password(password))
        user_service.record_success(user.user_id)
        return user_service.get_by_id(user.user_id) or user


_provider: AuthProvider = LocalAuthProvider()


def get_provider() -> AuthProvider:
    return _provider
