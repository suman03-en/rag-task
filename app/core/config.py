from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Palm Mind RAG & Booking API"
    api_v1_prefix: str = "/api/v1"

    # Gemini
    gemini_api_key: str = ""
    gemini_llm_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_fallback_model: str = "gemini-embedding-2"

    # PostgreSQL
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "documents"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_session_ttl_seconds: int = 86400
    chat_history_window: int = 20

    # Chunking & Retrieval
    default_chunk_size: int = 1000
    default_chunk_overlap: int = 200
    semantic_similarity_threshold: float = 0.75
    top_k_chunks: int = 5


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
