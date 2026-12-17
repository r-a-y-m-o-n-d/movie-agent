"""
Core configuration module.
Loads all settings from environment variables using Pydantic BaseSettings.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Application ──────────────────────────────────
    APP_NAME: str = "Movie Agent"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    # Run `npm run dev` in frontend/ when API starts (set AUTO_START_REACT_DEV=false to disable)
    AUTO_START_REACT_DEV: bool = False
    OPEN_REACT_BROWSER: bool = True
    REACT_DEV_URL: str = "http://127.0.0.1:5173"

    # ── OpenAI (graph + Pinecone embeddings) ─────────
    OPENAI_API_KEY: str = ""
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    # Comma-separated synthesis tiers (cheap → expensive). First tier used on initial synth.
    OPENAI_CHAT_MODEL_TIERS: str = "gpt-4o-mini,gpt-4o"
    OPENAI_CHAT_MODEL_CONTEXT: str = ""  # blank => first tier
    OPENAI_CHAT_MODEL_TOOLS: str = ""  # blank => first tier
    OPENAI_CHAT_MODEL_QUALITY: str = ""  # blank => first tier

    # ── Pinecone (movie RAG; optional) ─────────────────
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX_NAME: str = ""
    PINECONE_NAMESPACE: str = "movies"
    PINECONE_RETRIEVAL_TOP_K: int = 8
    # Minimum Pinecone similarity score (0–1) to keep a match; below = weak hit.
    PINECONE_MIN_SCORE: float = 0.35
    PINECONE_MAX_UNIQUE_MOVIES: int = 5
    PINECONE_CONTEXT_MAX_CHARS: int = 4000
    MOVIE_EMBED_MAX_OVERVIEW_CHARS: int = 1500
    MOVIE_MAX_CHUNKS_PER_MOVIE: int = 1

    # ── OMDb ─────────────────────────────────────────
    OMDB_API_KEY: str = ""
    OMDB_BASE_URL: str = "http://www.omdbapi.com/"

    # ── Database ─────────────────────────────────────
    DATABASE_URL: str = "mysql+aiomysql://CHANGE_ME:CHANGE_ME@localhost:3306/movie_agent"

    # ── Redis (semantic Q&A cache; vectors = OpenAI embedding dim) ──
    REDIS_URL: str = "redis://localhost:6379"
    # Must match the dimensionality of OPENAI_EMBEDDING_MODEL (1536 for text-embedding-3-small).
    REDIS_VECTOR_DIM: int = 1536
    # If True, an LLM must confirm a Redis semantic-cache hit before it is returned.
    SEMANTIC_CACHE_VERIFY: bool = True
    # RediSearch cosine distance upper bound for semantic cache hits
    # (lower means stricter matching).
    REDIS_SEMANTIC_CACHE_MAX_DISTANCE: float = 0.2

    # ── Abuse protection ──────────────────────────────
    RATE_LIMIT_ENABLED: bool = True
    CHAT_RATE_LIMIT_PER_MINUTE: int = 20
    CHAT_WS_RATE_LIMIT_PER_MINUTE: int = 20
    CHAT_WS_MAX_CONNECTIONS_PER_IP: int = 5

    # ── Answer quality (cache + graph + regenerate) ──
    QUALITY_MIN_SCORE: int = 6
    # At or above: stop model escalation (save cost). Should be >= QUALITY_MIN_SCORE.
    QUALITY_GOOD_ENOUGH: int = 8
    # Max synthesis runs per request (initial + retries after failed quality).
    MAX_SYNTHESIS_PASSES: int = 2
    # Conditional summarization threshold.
    HISTORY_SUMMARY_MIN_MESSAGES: int = 8
    # Rule-based quality gate threshold before invoking LLM quality eval.
    QUALITY_RULE_MIN_CHARS: int = 40

    # ── Firebase Auth (backend) ──────────────────────
    AUTH_ENABLED: bool = True
    # When True, skips Firebase verification and uses a fixed dev user (tests/local only).
    AUTH_DEV_BYPASS: bool = False
    FIREBASE_PROJECT_ID: str = ""
    # Path to service account JSON, or leave empty to use FIREBASE_CREDENTIALS_JSON env.
    FIREBASE_CREDENTIALS_PATH: str = ""
    # Raw JSON string of the Firebase service account (alternative to path).
    FIREBASE_CREDENTIALS_JSON: str = ""

    # ── Langfuse (local Docker or cloud) ──────────────
    # https://langfuse.com/docs — never commit keys.
    # Default True: if LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY are set, tracing runs.
    # Set LANGFUSE_ENABLED=false to disable even when keys are present.
    LANGFUSE_ENABLED: bool = True
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    # Langfuse UI base URL (local Docker default).
    LANGFUSE_HOST: str = "http://localhost:3000"
    # Name of the Langfuse project whose API keys you use (for metadata / docs).
    LANGFUSE_PROJECT_NAME: str = "movie-agent"

    @property
    def omdb_configured(self) -> bool:
        return bool(self.OMDB_API_KEY)

    @property
    def openai_configured(self) -> bool:
        return bool((self.OPENAI_API_KEY or "").strip())

    @property
    def pinecone_configured(self) -> bool:
        return bool(
            (self.PINECONE_API_KEY or "").strip() and (self.PINECONE_INDEX_NAME or "").strip()
        )

    @property
    def openai_chat_tiers(self) -> list[str]:
        raw = (self.OPENAI_CHAT_MODEL_TIERS or "").strip()
        if not raw:
            return ["gpt-4o-mini", "gpt-4o"]
        return [t.strip() for t in raw.split(",") if t.strip()]

    @property
    def langfuse_configured(self) -> bool:
        """True when Langfuse tracing should be active (explicit opt-out + keys)."""
        if not self.LANGFUSE_ENABLED:
            return False
        return bool(
            (self.LANGFUSE_PUBLIC_KEY or "").strip()
            and (self.LANGFUSE_SECRET_KEY or "").strip()
        )


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
