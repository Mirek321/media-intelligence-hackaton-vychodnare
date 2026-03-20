import functools

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env files."""

    prod: bool = False
    key_example: str = "example"
    logging_level: str = "info"
    feed_timeout_seconds: float = 8.0
    scraper_max_workers: int = 8

    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )


class MongoSettings(BaseSettings):
    """MongoDB settings."""

    uri: str
    db: str
    articles_collection: str = "articles"
    summaries_collection: str = "summaries"
    connect_timeout_ms: int = 5000
    server_selection_timeout_ms: int = 5000

    model_config = SettingsConfigDict(
        env_prefix="MONGO_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )


@functools.lru_cache()
def get_mongo_settings() -> MongoSettings:
    return MongoSettings()


class LLMSettings(BaseSettings):
    """LLM settings loaded from environment variables or .env files."""

    llm_azure_endpoint: str = "https://heavy.openai.azure.com/"
    llm_azure_api_key: str = "<api-key>"
    llm_azure_api_version: str = "2024-12-01-preview"
    llm_azure_deployment: str = "gpt-4.1"
    llm_max_completion_tokens: int = 16384
    llm_temperature: float | None = None
    llm_top_p: float | None = None
    llm_frequency_penalty: float | None = None
    llm_presence_penalty: float | None = None

    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )


class EmbeddingSettings(BaseSettings):
    """Embedding settings for article vector generation."""

    model_name: str = "all-MiniLM-L6-v2"
    batch_size: int = 64
    schedule_interval_minutes: int = 30

    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )


@functools.lru_cache()
def get_settings() -> Settings:
    return Settings()


@functools.lru_cache()
def get_llm_settings() -> LLMSettings:
    return LLMSettings()


@functools.lru_cache()
def get_embedding_settings() -> EmbeddingSettings:
    return EmbeddingSettings()


def initialize_app() -> None:
    get_settings()