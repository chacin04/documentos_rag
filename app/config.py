from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Application
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    max_upload_size_mb: int = Field(default=50, alias="MAX_UPLOAD_SIZE_MB")

    # LLM Provider Priority (comma-separated)
    llm_provider_priority: str = Field(
        default="local,openai,anthropic", alias="LLM_PROVIDER_PRIORITY"
    )

    # OpenAI
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", alias="OPENAI_BASE_URL"
    )
    openai_model: str = Field(default="gpt-4o", alias="OPENAI_MODEL")

    # Anthropic
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(
        default="claude-3-5-sonnet-20241022", alias="ANTHROPIC_MODEL"
    )

    # Local LLM (OpenAI-compatible)
    local_llm_base_url: str = Field(
        default="http://localhost:11434/v1", alias="LOCAL_LLM_BASE_URL"
    )
    local_llm_model: str = Field(default="mistralai/ministral-3-3b", alias="LOCAL_LLM_MODEL")
    local_llm_api_key: str = Field(default="not-needed", alias="LOCAL_LLM_API_KEY")

    # Embeddings
    embedding_model_openai: str = Field(
        default="text-embedding-3-small", alias="EMBEDDING_MODEL_OPENAI"
    )
    embedding_model_local: str = Field(
        default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL_LOCAL"
    )

    # Vector Store
    chroma_persist_dir: str = Field(
        default="./data/chroma", alias="CHROMA_PERSIST_DIR"
    )

    # RAG Configuration
    chunk_size: int = Field(default=500, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, alias="CHUNK_OVERLAP")
    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")

    # LLM Configuration
    llm_timeout_seconds: int = Field(default=30, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=3, alias="LLM_MAX_RETRIES")
    llm_temperature: float = Field(default=0.1, alias="LLM_TEMPERATURE")

    # Rate Limiting
    rate_limit_requests_per_minute: int = Field(
        default=100, alias="RATE_LIMIT_REQUESTS_PER_MINUTE"
    )

    model_config = {"env_file": ".env", "extra": "ignore"}

    @property
    def provider_priority_list(self) -> list[str]:
        return [p.strip() for p in self.llm_provider_priority.split(",")]


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
