"""Application settings, loaded from environment variables / backend/.env.

Every other module should import `settings` from here instead of reading
os.environ directly.
"""

from enum import Enum
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# config.py -> core -> app -> backend -> repo root
BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent


class LLMProvider(str, Enum):
    GEMINI = "gemini"
    OPENAI = "openai"


class Settings(BaseSettings):
    # Read backend/.env regardless of the directory the app is started from.
    # Real environment variables take precedence over the file.
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------- App ----------
    app_env: str = "development"
    log_level: str = "INFO"

    # ---------- LLM ----------
    llm_provider: LLMProvider = LLMProvider.GEMINI
    llm_model: str = "gemini-3.8-flash"
    gemini_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    # Provider calls can be slow (10-50 s observed for tiny prompts), so be generous.
    llm_timeout_seconds: float = 120.0
    # Transient failures (503, 504, timeouts, temporary 429 rate limits) are retried with exponential backoff and
    # jitter; auth errors, invalid requests and exhausted quotas never are. Delays never exceed the maximum.
    llm_max_retries: int = 3
    llm_retry_base_delay_seconds: float = 1.0
    llm_retry_max_delay_seconds: float = 30.0
    llm_temperature: float = 0.1
    llm_max_output_tokens: int = 4096
    # Gemini 3.x "thinking" level (LOW/MEDIUM/HIGH...). Empty string = provider default.
    llm_thinking_level: str = "LOW"

    # ---------- PostgreSQL ----------
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "incident_db"
    postgres_user: str = "incident_user"
    postgres_password: SecretStr = SecretStr("change_me")

    # ---------- Qdrant ----------
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "incident_knowledge"

    # ---------- Embeddings & reranking ----------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Must match the model's output size; verified at load time and when the
    # Qdrant collection is created. Changing the model means re-ingesting.
    embedding_dimension: int = 384
    # BGE retrieval models expect this prefix on queries (not on passages).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_batch_size: int = 32
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ---------- Uploads ----------
    upload_dir: str = "backend/uploads"

    # ---------- Derived values ----------
    @property
    def database_url(self) -> str:
        """SQLAlchemy URL for PostgreSQL via psycopg 3."""
        password = quote_plus(self.postgres_password.get_secret_value())
        user = quote_plus(self.postgres_user)
        return (
            f"postgresql+psycopg://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def upload_path(self) -> Path:
        """Absolute upload directory (relative values are resolved from the repo root)."""
        path = Path(self.upload_dir)
        return path if path.is_absolute() else REPO_ROOT / path

    @property
    def llm_api_key(self) -> str:
        """API key for the selected provider ('' if not set)."""
        key = (
            self.gemini_api_key
            if self.llm_provider is LLMProvider.GEMINI
            else self.openai_api_key
        )
        return key.get_secret_value()

    @property
    def llm_configured(self) -> bool:
        """True if the selected provider has an API key. LLM code should check this."""
        return bool(self.llm_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
