"""Errors the storage layer raises. They do not depend on any database."""


class DuplicateUser(Exception):
    """A user with this employee number already exists."""


class DuplicateDepartment(Exception):
    """A department with this name already exists."""


STORAGE_FULL_MESSAGE = "The database has no free disk space left. Contact the administrator."


class StorageFull(Exception):
    """The database refused to store more data because its disk is full (PostgreSQL SQLSTATE 53100, disk_full).
    The message is meant for the user (frontend/lib/utils.ts recognises it)."""

    def __init__(self):
        super().__init__(STORAGE_FULL_MESSAGE)
