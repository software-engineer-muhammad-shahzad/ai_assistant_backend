"""Authentication: login, logout, sessions and the rules that protect the routes.

Layout:
    errors.py      AuthError (a failed login)
    passwords.py   Argon2 hashing and the password rules
    tokens.py      JWT creation / checking
    provider.py    AuthProvider interface + LocalAuthProvider (database passwords)
                   -> an Active Directory / LDAP provider can be added here later
    deps.py        FastAPI dependencies: get_current_user, require_admin, require_knowledge_manager
    router.py      /api/auth/*
    create_admin.py  command that creates the first admin:  python -m backend.features.auth.create_admin

The people themselves (the User object, creating and editing them) are in features/users.
"""
