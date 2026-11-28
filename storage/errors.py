"""Errors the storage layer raises. They do not depend on any database."""


class DuplicateUser(Exception):
    """A user with this employee number already exists."""


class DuplicateDepartment(Exception):
    """A department with this name already exists."""


class StorageFull(Exception):
    """The database refused to store more data because its size limit is reached
    (Oracle Free: ORA-12954, 12 GB of user data). The message is meant for the user."""

    def __init__(self, limit_gb: float):
        super().__init__(
            f"Database storage limit reached (Oracle Free {limit_gb:g} GB). Contact the administrator.")
