from pathlib import Path
import os
import tempfile

from dotenv import load_dotenv

# Always load backend/.env, no matter which folder uvicorn is started from
BACKEND_DIR = Path(__file__).resolve().parents[1]      # the backend/ folder
load_dotenv(BACKEND_DIR / ".env")


class Settings:
    # Which database holds the chatbot's own data (documents, chunks, users, audit log): oracle | postgres.
    # Both storage backends exist (backend/storage/oracle, backend/storage/postgres); see docs/postgres_migration.md.
    db_backend: str = os.getenv("DB_BACKEND", "oracle").strip().lower()

    # Oracle 26ai (the chatbot's own database)
    oracle_user: str = os.getenv("ORACLE_USER", "safety_offline_db")
    oracle_password: str = os.getenv("ORACLE_PASSWORD", "")
    oracle_dsn: str = os.getenv("ORACLE_DSN", "localhost:1521/FREEPDB1")

    # PostgreSQL + pgvector (used only when DB_BACKEND=postgres). The password has no default and is never printed or logged.
    pg_host: str = os.getenv("PG_HOST") or "localhost"
    pg_port: int = int(os.getenv("PG_PORT") or "5432")
    pg_database: str = os.getenv("PG_DATABASE") or "safety_ai"
    pg_user: str = os.getenv("PG_USER") or "safety_app"
    pg_password: str = os.getenv("PG_PASSWORD", "")
    pg_pool_min: int = int(os.getenv("PG_POOL_MIN") or "1")
    pg_pool_max: int = int(os.getenv("PG_POOL_MAX") or "10")
    # PostgreSQL has no 12 GB limit: the Status page warns when the disk of the data directory has less than this % free.
    pg_disk_warn_free_percent: float = float(os.getenv("PG_DISK_WARN_FREE_PERCENT") or "15")
    # The PostgreSQL data folder, only needed when the server does not tell it (SHOW data_directory needs extra rights).
    pg_data_dir: str = os.getenv("PG_DATA_DIR", "").strip()

    ollama_host: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    embed_model: str = os.getenv("EMBED_MODEL", "bge-m3")
    chat_model: str = os.getenv("CHAT_MODEL", "qwen3.5:9b")
    # Thinking effort of gpt-oss models: low | medium | high (Qwen uses QWEN_THINK; other models are sent nothing)
    think_level: str = os.getenv("THINK_LEVEL", "low").strip().lower()
    # Files attached with the paperclip in a chat are removed after this many days (My Uploads files: USER_UPLOAD_DAYS)
    chat_attachment_days: int = int(os.getenv("CHAT_ATTACHMENT_DAYS") or "5")
    # The records database (Oracle 12c, read-only) is not connected yet: the "Records database" choice in the chat
    # stays disabled until this is true and a query catalog exists (features/chat/records.py)
    records_enabled: bool = os.getenv("RECORDS_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    # One attached document up to this many characters goes to the model whole; larger ones are read in parts
    doc_full_text_max_chars: int = int(os.getenv("DOC_FULL_TEXT_MAX_CHARS") or "12000")
    # Qwen3 / Qwen3.5 models take only think = true or false (false = faster on a laptop)
    qwen_think: bool = os.getenv("QWEN_THINK", "false").strip().lower() in ("1", "true", "yes", "on")
    # How long a request to Ollama may take (seconds). A CPU laptop answers slowly.
    ollama_timeout_seconds: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS") or "900")

    # Chat answers: a chunk must be at least this similar (0 to 1) to be used
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.40"))
    # Keep chunks scoring within this distance of the best chunk (best - gap)
    relative_gap: float = float(os.getenv("RELATIVE_GAP", "0.06"))
    # At most this many chunks are sent to the chat model
    max_chunks: int = int(os.getenv("MAX_CHUNKS", "5"))
    # How many chunks to fetch from Oracle before the filtering above
    # (used for the vector search AND for the keyword search)
    search_top_k: int = int(os.getenv("SEARCH_TOP_K", "20"))

    # Language of the answer to an Urdu / mixed question: "english" or "same_as_question"
    answer_language: str = os.getenv("ANSWER_LANGUAGE", "english").strip().lower()

    # Suggested follow-up questions under an answer (written by the same chat model, in the
    # same call as the answer). 0 = off, at most 5.
    followup_suggestions: int = int(os.getenv("FOLLOWUP_SUGGESTIONS") or "3")

    # Oracle Free keeps at most 12 GB of user data. The Status page shows how much is used and warns
    # the administrators when usage is above DB_STORAGE_WARN_PERCENT.
    db_storage_limit_gb: float = float(os.getenv("DB_STORAGE_LIMIT_GB") or "12")
    db_storage_warn_percent: float = float(os.getenv("DB_STORAGE_WARN_PERCENT") or "70")

    # Hybrid search: "vector", "keyword" (Oracle Text) or "hybrid" (both, merged)
    search_mode: str = os.getenv("SEARCH_MODE", "hybrid").strip().lower()
    # Reciprocal Rank Fusion constant: score = sum of 1 / (RRF_K + rank)
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    # A question is also answered when the top keyword hit scores at least this (0-100),
    # even if the vector similarity is low (exact terms: acronyms, codes)
    keyword_min_score: float = float(os.getenv("KEYWORD_MIN_SCORE", "30"))
    # The same gate for PostgreSQL. Oracle's keyword SCORE is 0-100; PostgreSQL's ts_rank_cd(..., 32) is 0-1, so it needs its
    # own number (used only when DB_BACKEND=postgres): see backend/.env.example.
    pg_keyword_min_rank: float = float(os.getenv("PG_KEYWORD_MIN_RANK") or "0.09")
    # The best N keyword hits are always kept, whatever their vector similarity
    keyword_keep_top: int = int(os.getenv("KEYWORD_KEEP_TOP", "2"))

    # Chunking (characters) and embedding batch size
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    embed_batch_size: int = int(os.getenv("EMBED_BATCH_SIZE", "16"))

    # OCR (Tesseract runs locally, no internet needed)
    tesseract_cmd: str = os.getenv(
        "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    # Language codes installed in Tesseract, joined with "+", e.g. "eng+ara"
    ocr_langs: str = os.getenv("OCR_LANGS", "eng")

    # Knowledge base folder: reserved for files placed there by hand (the later
    # folder scan). The upload button does NOT save files here any more.
    knowledge_base_dir: str = os.getenv(
        "KNOWLEDGE_BASE_DIR", str(BACKEND_DIR / "knowledge_base")
    )
    # Uploaded files are NOT stored. They wait in this temporary folder (default:
    # the system temp folder, outside the project) only while being indexed, and
    # are always deleted afterwards. The database keeps the text and vectors.
    upload_staging_dir: str = os.getenv(
        "UPLOAD_STAGING_DIR",
        str(Path(tempfile.gettempdir()) / "safety_assistant_uploads"),
    )
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "50"))

    # Test helper: file (name inside backend/, or a full path) whose extracted
    # text is printed in the terminal when the server starts. Empty = off.
    startup_extract_file: str = os.getenv(
        "STARTUP_EXTRACT_FILE", "scanned_incident_report.pdf"
    )

    # Explicit origins only (the login cookie does not work with "*")
    cors_origins: list[str] = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
        if origin.strip()
    ]

    # Login. JWT_SECRET is required (checked below). Generate one with:
    #   python -c "import secrets; print(secrets.token_urlsafe(64))"
    jwt_secret: str = os.getenv("JWT_SECRET", "").strip()
    token_hours: float = float(os.getenv("TOKEN_HOURS", "8"))
    # false for local http://localhost, true on the server (https)
    cookie_secure: bool = os.getenv("COOKIE_SECURE", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    # The short login given to a user who must change the password first
    limited_token_minutes: float = float(os.getenv("LIMITED_TOKEN_MINUTES", "15"))
    # Only true behind your own reverse proxy: take the client IP from X-Forwarded-For
    trust_proxy_headers: bool = os.getenv(
        "TRUST_PROXY_HEADERS", "false"
    ).strip().lower() in ("1", "true", "yes")

    # Temporary MANAGE_KNOWLEDGE permission: longest allowed grant, in days
    max_grant_days: int = int(os.getenv("MAX_GRANT_DAYS", "90"))
    # Audit rows older than this are removed by the daily background job
    # Monthly archiving (admin only, never automatic). Complete calendar months older than this many months
    # are "ready to archive"; the newest ones stay in the database. The files go to ARCHIVE_DIR (outside the database).
    chat_keep_months: int = int(os.getenv("CHAT_KEEP_MONTHS") or "2")
    audit_keep_months: int = int(os.getenv("AUDIT_KEEP_MONTHS") or "2")
    archive_dir: str = os.getenv("ARCHIVE_DIR") or r"D:\ai_assitant\archives"

    # Users' own documents: kept in <USER_UPLOADS_DIR>/<employee_no>/ and removed
    # (file and index) USER_UPLOAD_DAYS after they are uploaded
    user_uploads_dir: str = os.getenv("USER_UPLOADS_DIR") or str(
        BACKEND_DIR / "user_uploads"
    )
    user_upload_days: int = int(os.getenv("USER_UPLOAD_DAYS", "5"))

    # ---- Offline speech (models are on disk; nothing is ever downloaded) ----
    speech_enabled: bool = os.getenv("SPEECH_ENABLED", "true").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    # speech-to-text: faster-whisper, CTranslate2 model folder
    whisper_model_dir: str = (
        os.getenv("WHISPER_MODEL_DIR")
        or r"D:\safety_offline_kit\speech_models\whisper-large-v3-turbo"
    )
    whisper_device: str = (
        (os.getenv("WHISPER_DEVICE") or "cpu").strip().lower()
    )  # cpu | cuda
    # empty = int8 on cpu, float16 on cuda
    whisper_compute_type: str = (
        (os.getenv("WHISPER_COMPUTE_TYPE") or "").strip().lower()
    )
    whisper_cpu_threads: int = int(os.getenv("WHISPER_CPU_THREADS") or "4")
    stt_language: str = (
        (os.getenv("STT_LANGUAGE") or "auto").strip().lower()
    )  # auto | en | ur
    # Pakistan: speech detected as Hindi is really Urdu, so it is transcribed again as Urdu
    stt_hindi_as_urdu: bool = os.getenv(
        "STT_HINDI_AS_URDU", "true"
    ).strip().lower() in ("1", "true", "yes")
    max_audio_seconds: int = int(os.getenv("MAX_AUDIO_SECONDS") or "60")
    max_audio_mb: int = int(os.getenv("MAX_AUDIO_MB") or "10")
    # text-to-speech: Piper voice (.onnx next to its .onnx.json)
    piper_voice_path: str = (
        os.getenv("PIPER_VOICE_PATH")
        or r"D:\safety_offline_kit\speech_models\piper\en_US-lessac-medium.onnx"
    )
    tts_max_chars: int = int(os.getenv("TTS_MAX_CHARS") or "3000")


    def keyword_gate(self) -> float:
        """The keyword score a chunk needs to let a question through when the vector search is not convinced."""
        return self.pg_keyword_min_rank if self.db_backend == "postgres" else self.keyword_min_score

    def keyword_gate_name(self) -> str:
        return "PG_KEYWORD_MIN_RANK" if self.db_backend == "postgres" else "KEYWORD_MIN_SCORE"


settings = Settings()

MIN_JWT_SECRET_CHARS = 32
if len(settings.jwt_secret) < MIN_JWT_SECRET_CHARS:
    raise RuntimeError(
        "JWT_SECRET is missing or too short (need at least "
        f"{MIN_JWT_SECRET_CHARS} characters). Add it to backend/.env. Generate one with:\n"
        '    python -c "import secrets; print(secrets.token_urlsafe(64))"'
    )
if "*" in settings.cors_origins:
    raise RuntimeError(
        "CORS_ORIGINS must list explicit origins, not '*' (login cookie)."
    )

ANSWER_LANGUAGES = ("english", "same_as_question")
if settings.answer_language not in ANSWER_LANGUAGES:
    print(
        f"[config] ANSWER_LANGUAGE '{settings.answer_language}' is not valid "
        f"(use one of {', '.join(ANSWER_LANGUAGES)}); using 'english'.",
        flush=True,
    )
    settings.answer_language = "english"

if settings.db_storage_limit_gb <= 0:
    print("[config] DB_STORAGE_LIMIT_GB must be above 0; using 12.", flush=True)
    settings.db_storage_limit_gb = 12.0
if not 0 < settings.db_storage_warn_percent <= 100:
    print("[config] DB_STORAGE_WARN_PERCENT must be above 0 and at most 100; using 70.", flush=True)
    settings.db_storage_warn_percent = 70.0

DB_BACKENDS = ("oracle", "postgres")
if settings.db_backend not in DB_BACKENDS:
    raise RuntimeError(
        f"DB_BACKEND '{settings.db_backend}' is not supported (use one of: {', '.join(DB_BACKENDS)}). "
        "See docs/postgres_migration.md."
    )
if not 1 <= settings.pg_port <= 65535:
    print("[config] PG_PORT must be between 1 and 65535; using 5432.", flush=True)
    settings.pg_port = 5432
if settings.pg_pool_min < 1:
    print("[config] PG_POOL_MIN must be at least 1; using 1.", flush=True)
    settings.pg_pool_min = 1
if settings.pg_pool_max < settings.pg_pool_min:
    print(f"[config] PG_POOL_MAX must not be below PG_POOL_MIN; using {max(10, settings.pg_pool_min)}.", flush=True)
    settings.pg_pool_max = max(10, settings.pg_pool_min)
if not 0 < settings.pg_disk_warn_free_percent < 100:
    print("[config] PG_DISK_WARN_FREE_PERCENT must be above 0 and below 100; using 15.", flush=True)
    settings.pg_disk_warn_free_percent = 15.0
if settings.db_backend == "postgres" and not settings.pg_password:
    # only the NAME of the setting is mentioned, never a value
    raise RuntimeError("PG_PASSWORD is required when DB_BACKEND=postgres (set it in backend/.env).")

if settings.chat_attachment_days < 1:
    print("[config] CHAT_ATTACHMENT_DAYS must be at least 1; using 5.", flush=True)
    settings.chat_attachment_days = 5
if settings.doc_full_text_max_chars < 2000:
    print("[config] DOC_FULL_TEXT_MAX_CHARS must be at least 2000; using 12000.", flush=True)
    settings.doc_full_text_max_chars = 12000
if settings.chat_keep_months < 1:
    print("[config] CHAT_KEEP_MONTHS must be at least 1; using 2.", flush=True)
    settings.chat_keep_months = 2
if settings.audit_keep_months < 1:
    print("[config] AUDIT_KEEP_MONTHS must be at least 1; using 2.", flush=True)
    settings.audit_keep_months = 2

THINK_LEVELS = ("low", "medium", "high")
if settings.think_level not in THINK_LEVELS:
    print(
        f"[config] THINK_LEVEL '{settings.think_level}' is not valid "
        f"(use one of {', '.join(THINK_LEVELS)}); using 'low'.",
        flush=True,
    )
    settings.think_level = "low"
if settings.ollama_timeout_seconds <= 0:
    print("[config] OLLAMA_TIMEOUT_SECONDS must be above 0; using 900.", flush=True)
    settings.ollama_timeout_seconds = 900.0

if not 0 <= settings.followup_suggestions <= 5:
    print(
        f"[config] FOLLOWUP_SUGGESTIONS {settings.followup_suggestions} is not valid "
        "(use 0 to 5, 0 = off); using 3.",
        flush=True,
    )
    settings.followup_suggestions = 3

SEARCH_MODES = ("vector", "keyword", "hybrid")
if settings.search_mode not in SEARCH_MODES:
    # A typo in backend/.env must not stop the server: fall back and say so.
    print(
        f"[config] SEARCH_MODE '{settings.search_mode}' is not valid "
        f"(use one of {', '.join(SEARCH_MODES)}); using 'hybrid'.",
        flush=True,
    )
    settings.search_mode = "hybrid"
