from functools import lru_cache
from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_think: bool = False
    ollama_timeout_seconds: float = 180.0
    anthropic_api_key: str | None = None
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    generator_model: str = "gemma4:12b"
    critic_model: str = "gemma4:12b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    qdrant_url: str | None = None
    api_keys: dict[str, str] = Field(default_factory=dict, repr=False)
    ingest_per_minute: int = 10
    queries_per_minute: int = 30
    data_dir: Path = Path("./data")
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    top_k: int = Field(default=5, ge=1, le=20)
    max_attempts: int = Field(default=1, ge=1, le=3)
    context_max_chars: int = 12000
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True)

    @field_validator("api_keys")
    @classmethod
    def validate_keys(cls, keys):
        if len(set(keys.values())) != len(keys) or any(
            not user.strip() or len(key) < 16 or not key.isascii() or not key.isprintable()
            or key != key.strip() for user, key in keys.items()
        ):
            raise ValueError("Use distinct API keys of at least 16 printable ASCII characters")
        return keys

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "metadata.sqlite3"


@lru_cache
def get_settings() -> Settings:
    return Settings()
