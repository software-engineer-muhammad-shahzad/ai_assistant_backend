from pathlib import Path
import os
import tempfile
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

# Always load backend/.env, no matter which folder uvicorn is started from
BACKEND_DIR = Path(__file__).resolve().parents[1]      # the backend/ folder
load_dotenv(BACKEND_DIR / ".env")


class Settings:
    # The chatbot's own database: PostgreSQL + pgvector. The password has no default and is never printed or logged.
    pg_host: str = os.getenv("PG_HOST") or "localhost"
    pg_port: int = int(os.getenv("PG_PORT") or "5432")
    pg_database: str = os.getenv("PG_DATABASE") or "safety_ai"
    pg_user: str = os.getenv("PG_USER") or "safety_app"
    pg_password: str = os.getenv("PG_PASSWORD", "")
    pg_pool_min: int = int(os.getenv("PG_POOL_MIN") or "1")
    pg_pool_max: int = int(os.getenv("PG_POOL_MAX") or "10")
    # The Status page warns when the disk of the data directory has less than this % free.
    pg_disk_warn_free_percent: float = float(os.getenv("PG_DISK_WARN_FREE_PERCENT") or "15")
    # The PostgreSQL data folder, only needed when the server does not tell it (SHOW data_directory needs extra rights).
    pg_data_dir: str = os.getenv("PG_DATA_DIR", "").strip()

    ollama_host: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    embed_model: str = os.getenv("EMBED_MODEL", "bge-m3")
    chat_model: str = os.getenv("CHAT_MODEL", "qwen3.5:9b")
    # Files attached with the paperclip in a chat are removed after this many days (My Uploads files: USER_UPLOAD_DAYS)
    chat_attachment_days: int = int(os.getenv("CHAT_ATTACHMENT_DAYS") or "5")
    # The records database (a later phase) is not connected yet: the "Records database" choice in the chat
    # stays disabled until this is true and a query catalog exists (features/chat/records.py)
    records_enabled: bool = os.getenv("RECORDS_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    # One attached document up to this many characters goes to the model whole; larger ones are read in parts
    doc_full_text_max_chars: int = int(os.getenv("DOC_FULL_TEXT_MAX_CHARS") or "12000")
    # Thinking on (true) or off (false) for the chat model. Only sent to models that support it (core/llm.py MODEL_PROFILES).
    chat_think: bool = os.getenv("CHAT_THINK", "false").strip().lower() in ("1", "true", "yes", "on")
    # The ONE context window (tokens) of every chat-model call: answers, follow-up rewrite, translation, document questions.
    # The same value everywhere, so Ollama never reloads the model between two calls.
    chat_num_ctx: int = int(os.getenv("CHAT_NUM_CTX") or "4096")
    # How long Ollama keeps a model in memory after its last use ("24h", "-1" = forever, "0" = unload at once)
    ollama_keep_alive: str = (os.getenv("OLLAMA_KEEP_ALIVE") or "24h").strip()
    # How long a request to Ollama may take (seconds). A CPU laptop answers slowly.
    ollama_timeout_seconds: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS") or "900")

    # Chat answers: a chunk must be at least this similar (0 to 1) to be used
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.40"))
    # Keep chunks scoring within this distance of the best chunk (best - gap)
    relative_gap: float = float(os.getenv("RELATIVE_GAP", "0.06"))
    # At most this many chunks are sent to the chat model
    max_chunks: int = int(os.getenv("MAX_CHUNKS", "5"))
    # How many chunks to fetch from the database before the filtering above
    # (used for the vector search AND for the keyword search)
    search_top_k: int = int(os.getenv("SEARCH_TOP_K", "20"))

    # Reranker (bge-reranker-v2-m3, run locally with ONNX Runtime from a model folder; nothing is downloaded at run time).
    # Off = exactly the search described above. On = the search returns RERANK_CANDIDATES candidates, the reranker scores each
    # one against the question, the best RERANK_TOP_K are kept, and a best score below RERANK_MIN_SCORE means "not found".
    rerank_enabled: bool = os.getenv("RERANK_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    rerank_model_path: str = os.getenv("RERANK_MODEL_PATH", "").strip()          # the folder with tokenizer.json and onnx/
    rerank_model_file: str = os.getenv("RERANK_MODEL_FILE", "onnx/model_int8.onnx").strip()
    rerank_device: str = os.getenv("RERANK_DEVICE", "auto").strip().lower()      # auto | cpu | cuda
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES") or "30")
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K") or "5")
    rerank_min_score: float = float(os.getenv("RERANK_MIN_SCORE") or "0")         # 0 to 1 (the reranker's relevance probability)
    rerank_max_per_doc: int = int(os.getenv("RERANK_MAX_PER_DOC") or "0")         # 0 = no limit per document
    rerank_max_tokens: int = int(os.getenv("RERANK_MAX_TOKENS") or "512")         # question + chunk, longer text is cut for scoring only
    rerank_batch_size: int = int(os.getenv("RERANK_BATCH_SIZE") or "8")

    # Language of the answer to an Urdu / mixed question: "english" or "same_as_question"
    answer_language: str = os.getenv("ANSWER_LANGUAGE", "same_as_question").strip().lower()

    # The answer itself: temperature 0 and a fixed seed, so the same question with the same sources gives the same answer
    answer_temperature: float = float(os.getenv("ANSWER_TEMPERATURE") or "0")
    answer_seed: int = int(os.getenv("ANSWER_SEED") or "42")

    # Suggested follow-up questions under an answer (written by the same chat model, in the
    # same call as the answer). 0 = off, at most 5.
    followup_suggestions: int = int(os.getenv("FOLLOWUP_SUGGESTIONS") or "3")
    # The suggestions are written by their own short call AFTER the answer (features/chat/suggest.py), with a little randomness,
    # so the same question asked again gets slightly different suggestions. The ANSWER call stays deterministic.
    suggestion_temperature: float = float(os.getenv("SUGGESTION_TEMPERATURE") or "0.7")
    # "What else can I ask?": new suggestions from the same sources, at most this many clicks per answer (0 = no button)
    more_suggestions_max_rounds: int = int(os.getenv("MORE_SUGGESTIONS_MAX_ROUNDS") or "2")
    examples_enabled: bool = (os.getenv("EXAMPLES_ENABLED") or "true").strip().lower() not in ("0", "false", "no", "off")
    example_min_score: float = float(os.getenv("EXAMPLE_MIN_SCORE") or "0.6")
    examples_pages_per_question: int = int(os.getenv("EXAMPLES_PAGES_PER_QUESTION") or "20")
    examples_min_per_doc: int = int(os.getenv("EXAMPLES_MIN_PER_DOC") or "3")
    examples_max_per_doc: int = int(os.getenv("EXAMPLES_MAX_PER_DOC") or "15")

    # A follow-up question ("And for alkalis?") is rewritten into a complete question BEFORE the search, by the chat model,
    # but only when the chat already has earlier messages. Failure or a timeout = the question is searched as typed.
    condense_enabled: bool = os.getenv("CONDENSE_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
    condense_timeout_seconds: float = float(os.getenv("CONDENSE_TIMEOUT_SECONDS") or "45")
    condense_turns: int = int(os.getenv("CONDENSE_TURNS") or "3")      # how many of the last question+answer pairs it reads

    # A weak search (best reranker score below RERANK_MIN_SCORE) is tried once more with a rewritten question.
    second_chance_enabled: bool = os.getenv("SECOND_CHANCE_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
    # Typo-tolerant word search (pg_trgm, sql/postgres/12_trigram.sql) as a third list in the hybrid merge.
    trigram_enabled: bool = os.getenv("TRIGRAM_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")

    # Hybrid search: "vector", "keyword" (full-text search) or "hybrid" (both, merged)
    search_mode: str = os.getenv("SEARCH_MODE", "hybrid").strip().lower()
    # Reciprocal Rank Fusion constant: score = sum of 1 / (RRF_K + rank)
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    # A question is also answered when the top keyword hit ranks at least this (0 to 1: PostgreSQL ts_rank_cd(..., 32)),
    # even if the vector similarity is low (exact terms: acronyms, codes). See backend/.env.example.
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
    # Logged out after this many minutes without activity (0 = never); the server enforces it (login_sessions table)
    idle_timeout_minutes: float = float(os.getenv("IDLE_TIMEOUT_MINUTES", "5"))
    # The short login given to a user who must change the password first
    limited_token_minutes: float = float(os.getenv("LIMITED_TOKEN_MINUTES", "15"))
    # Only true behind your own reverse proxy: take the client IP from X-Forwarded-For
    trust_proxy_headers: bool = os.getenv(
        "TRUST_PROXY_HEADERS", "false"
    ).strip().lower() in ("1", "true", "yes")

    # The time zone people read: the times in CSV exports and the calendar months of the archive. The database and the
    # API keep using UTC.
    display_timezone: str = os.getenv("DISPLAY_TIMEZONE", "").strip() or "Asia/Karachi"

    # Temporary MANAGE_KNOWLEDGE permission: longest allowed grant, in days
    max_grant_days: int = int(os.getenv("MAX_GRANT_DAYS", "90"))
    # Audit rows older than this are removed by the daily background job
    # Monthly archiving (admin only, never automatic). Complete calendar months older than this many months
    # are "ready to archive"; the newest ones stay in the database. The files go to ARCHIVE_DIR (outside the database).
    # A month is the calendar month in DISPLAY_TIMEZONE.
    chat_keep_months: int = int(os.getenv("CHAT_KEEP_MONTHS") or "2")
    audit_keep_months: int = int(os.getenv("AUDIT_KEEP_MONTHS") or "2")
    # Thumbs up / down on answers is kept longer than chats: it is what the system is improved from
    feedback_keep_months: int = int(os.getenv("FEEDBACK_KEEP_MONTHS") or "12")
    # "Add to test set" on the Feedback page writes here (outside Git)
    feedback_candidates_file: str = os.getenv("FEEDBACK_CANDIDATES_FILE") or r"D:\safety_eval\sets\feedback_candidates.jsonl"
    archive_dir: str = os.getenv("ARCHIVE_DIR") or r"D:\ai_assitant\archives"

    # Backups (python -m backend.ops.backup): one folder per run in BACKUP_DIR (outside the project); the newest
    # BACKUP_KEEP are kept. PG_BIN is the bin folder of PostgreSQL (pg_dump, pg_restore).
    backup_dir: str = os.getenv("BACKUP_DIR") or r"D:\safety_backups"
    backup_keep: int = int(os.getenv("BACKUP_KEEP") or "14")
    pg_bin: str = os.getenv("PG_BIN") or r"C:\Program Files\PostgreSQL\19\bin"
    # The PostgreSQL administrator, used only by "backup --restore" (its password is asked then, and never stored)
    pg_admin_user: str = os.getenv("PG_ADMIN_USER") or "postgres"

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

if settings.idle_timeout_minutes < 0:
    raise RuntimeError("IDLE_TIMEOUT_MINUTES cannot be negative (0 = never log out for inactivity).")

ANSWER_LANGUAGES = ("english", "same_as_question")
if settings.answer_language not in ANSWER_LANGUAGES:
    print(
        f"[config] ANSWER_LANGUAGE '{settings.answer_language}' is not valid "
        f"(use one of {', '.join(ANSWER_LANGUAGES)}); using 'same_as_question'.",
        flush=True,
    )
    settings.answer_language = "same_as_question"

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
if not settings.pg_password:
    # only the NAME of the setting is mentioned, never a value
    raise RuntimeError("PG_PASSWORD is required (set it in backend/.env).")

try:
    ZoneInfo(settings.display_timezone)
except Exception:                      # unknown name, or something that is not a name at all
    # Stop here: guessing a zone would silently move events between archive months.
    raise RuntimeError(
        f"DISPLAY_TIMEZONE '{settings.display_timezone}' is not a known time zone (for example: Asia/Karachi). "
        "Correct it in backend/.env."
    )

if settings.backup_keep < 1:
    print("[config] BACKUP_KEEP must be at least 1; using 14.", flush=True)
    settings.backup_keep = 14
if settings.chat_attachment_days < 1:
    print("[config] CHAT_ATTACHMENT_DAYS must be at least 1; using 5.", flush=True)
    settings.chat_attachment_days = 5
if settings.doc_full_text_max_chars < 2000:
    print("[config] DOC_FULL_TEXT_MAX_CHARS must be at least 2000; using 12000.", flush=True)
    settings.doc_full_text_max_chars = 12000
if settings.chat_keep_months < 1:
    print("[config] CHAT_KEEP_MONTHS must be at least 1; using 2.", flush=True)
    settings.chat_keep_months = 2
if settings.feedback_keep_months < 1:
    print("[config] FEEDBACK_KEEP_MONTHS must be at least 1; using 12.", flush=True)
    settings.feedback_keep_months = 12
if settings.audit_keep_months < 1:
    print("[config] AUDIT_KEEP_MONTHS must be at least 1; using 2.", flush=True)
    settings.audit_keep_months = 2

for _old, _new in (("THINK_LEVEL", None), ("QWEN_THINK", "CHAT_THINK")):
    if os.getenv(_old) is not None:
        print(f"[config] {_old} is no longer used" + (f"; rename it to {_new}." if _new else "; remove it from .env."), flush=True)
if settings.rerank_device not in ("auto", "cpu", "cuda"):
    print(f"[config] RERANK_DEVICE '{settings.rerank_device}' is not valid (auto, cpu or cuda); using 'auto'.", flush=True)
    settings.rerank_device = "auto"
for _name, _low, _default in (("rerank_candidates", 1, 30), ("rerank_top_k", 1, 5), ("rerank_max_tokens", 64, 512),
                              ("rerank_batch_size", 1, 8), ("rerank_max_per_doc", 0, 0)):
    if getattr(settings, _name) < _low:
        print(f"[config] {_name.upper()} must be at least {_low}; using {_default}.", flush=True)
        setattr(settings, _name, _default)
if not 0.0 <= settings.rerank_min_score <= 1.0:
    print("[config] RERANK_MIN_SCORE must be between 0 and 1; using 0.", flush=True)
    settings.rerank_min_score = 0.0
if settings.chat_num_ctx < 1024:
    print("[config] CHAT_NUM_CTX must be at least 1024; using 4096.", flush=True)
    settings.chat_num_ctx = 4096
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

if not 0 <= settings.suggestion_temperature <= 1.5:
    print("[config] SUGGESTION_TEMPERATURE must be 0 to 1.5; using 0.7.", flush=True)
    settings.suggestion_temperature = 0.7

if not 0 <= settings.more_suggestions_max_rounds <= 5:
    print("[config] MORE_SUGGESTIONS_MAX_ROUNDS must be 0 to 5 (0 = no button); using 2.", flush=True)
    settings.more_suggestions_max_rounds = 2

if not 0 <= settings.example_min_score <= 1:
    print("[config] EXAMPLE_MIN_SCORE must be 0 to 1; using 0.6.", flush=True)
    settings.example_min_score = 0.6

if settings.examples_pages_per_question < 1:
    print("[config] EXAMPLES_PAGES_PER_QUESTION must be at least 1; using 20.", flush=True)
    settings.examples_pages_per_question = 20

if not 1 <= settings.examples_min_per_doc <= 50:
    print("[config] EXAMPLES_MIN_PER_DOC must be 1 to 50; using 3.", flush=True)
    settings.examples_min_per_doc = 3

if not settings.examples_min_per_doc <= settings.examples_max_per_doc <= 50:
    print("[config] EXAMPLES_MAX_PER_DOC must be between EXAMPLES_MIN_PER_DOC and 50; using 15.", flush=True)
    settings.examples_max_per_doc = max(15, settings.examples_min_per_doc)

if settings.condense_timeout_seconds <= 0:
    print("[config] CONDENSE_TIMEOUT_SECONDS must be above 0; using 45.", flush=True)
    settings.condense_timeout_seconds = 45.0

if not 1 <= settings.condense_turns <= 5:
    print("[config] CONDENSE_TURNS must be 1 to 5; using 3.", flush=True)
    settings.condense_turns = 3

SEARCH_MODES = ("vector", "keyword", "hybrid")
if settings.search_mode not in SEARCH_MODES:
    # A typo in backend/.env must not stop the server: fall back and say so.
    print(
        f"[config] SEARCH_MODE '{settings.search_mode}' is not valid "
        f"(use one of {', '.join(SEARCH_MODES)}); using 'hybrid'.",
        flush=True,
    )
    settings.search_mode = "hybrid"
