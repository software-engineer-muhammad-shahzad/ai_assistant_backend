"""Login errors."""
from __future__ import annotations


class AuthError(Exception):
    """Login failed. `status` is the HTTP status the route should answer with.

    code: bad_credentials | locked | locked_now | disabled | expired
    """

    def __init__(self, message: str, status: int = 401, code: str = "bad_credentials",
                 user_id: int | None = None, username: str | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.user_id = user_id
        self.username = username
