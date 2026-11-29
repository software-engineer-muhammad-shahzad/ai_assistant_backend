# Department profiles

One codebase serves several departments. Each department runs its **own instance** (own database, `.env`, address), and
a **profile** says what makes that instance the department's assistant. The full design is in
`docs/department_profiles.md`.

> **No secrets, no personal data, no confidential records in a profile.** This repository is public. No passwords, keys,
> server addresses, account names, real people, real incidents, or copies of a department's documents or data.

## Layout

```
backend/profiles/
  <id>/                  the folder name is the profile id (small letters, digits, - and _)
    profile.toml         identity, texts, settings, feature switches
```

Planned later: `prompts/`, `words/`, `records/`, `evaluation/`, `assets/`.

An instance chooses its profile in `backend/.env`:

```
DEPARTMENT_PROFILE=safety        # default
PROFILES_DIR=                    # default: backend/profiles
```

## `profile.toml`

| Section | Content |
|---|---|
| `[identity]` | `id` (same as the folder), `name`, `description` |
| `[texts]` | the source names and the sentences the backend shows to users |
| `[settings]` | retention, upload limits and types, answer language, follow-up count, speech, OCR languages |
| `[features]` | switches for features only some departments use (`records_enabled`) |

Every key is required. The server does not start when the file is missing, a key is missing or unknown, or a value has
the wrong type; the message names the file and the key. The file is read once, at start: restart after a change.

## Profile, `.env` or code?

| Put it in | When |
|---|---|
| the **profile** | it is what a department calls things or how it wants to work: names, texts, retention, limits |
| **`.env`** | it belongs to one server: secrets, database, addresses, folders, models, ports. `.env` may also **override a setting or feature switch** of the profile (`CHAT_KEEP_MONTHS`, `MAX_UPLOAD_MB`, `RECORDS_ENABLED` …); it can never override texts. The start log names the overridden settings |
| the **code** | it is how the application works, for every department: search, security, audit, ingestion. A feature only one department wants is shared code behind a switch |

## Adding a profile

Copy `safety/` to a new folder, set `[identity] id` to the folder name, change the texts and settings, set
`DEPARTMENT_PROFILE` in that instance's `.env`, and restart. Until the prompts and word lists move into profiles, the
model's instructions and the pages of the web application still speak about safety.
