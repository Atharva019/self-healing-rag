from functools import lru_cache
from pathlib import Path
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
    data_dir: Path = Path("./data")
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    top_k: int = 5
    max_attempts: int = 1
    context_max_chars: int = 12000
    max_upload_bytes: int = 10 * 1024 * 1024
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "metadata.sqlite3"


@lru_cache
def get_settings() -> Settings:
    return Settings()
