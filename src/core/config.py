from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ResearchLens"
    environment: str = "development"
    debug: bool = True

    database_url: str = "sqlite:///./data/researchlens.db"

    qdrant_path: str = "data/qdrant"
    qdrant_url: str | None = None
    qdrant_collection: str = "researchlens_documents"

    embedding_model: str = "BAAI/bge-small-en-v1.5"

    reranker_model: str = (
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    upload_dir: str = "data/uploads"
    max_upload_size_mb: int = 50

    dense_top_k: int = 30
    hybrid_top_k: int = 10
    rerank_top_k: int = 5

    evidence_threshold: float = -5.0

    llm_provider: str = "groq"
    llm_model: str = "llama-3.3-70b-versatile"

    groq_api_key: str | None = None
    openai_api_key: str | None = None

    # Custom authentication — JWT secret key
    # Change this to a long random string in production!
    jwt_secret_key: str = "researchlens-dev-secret-please-change-in-production"

    chunk_size: int = 800
    chunk_overlap: int = 200
    context_filter_min_score: float = -5.0
    context_filter_margin: float = 6.0
    min_contexts: int = 1
    max_contexts: int = 5
    enable_claim_verification: bool = True
    debug_mode: bool = False
    max_file_size_bytes: int = 52428800

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()