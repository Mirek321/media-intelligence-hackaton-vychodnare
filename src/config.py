import functools
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Application-level settings loaded from environment variables or .env files."""

    env: str = "development"
    log_level: str = "info"
    feed_timeout_seconds: float = 8.0
    port: int = 8000
    scraper_max_workers: int = 8

    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    @property
    def is_production(self) -> bool:
        return self.env.lower() == "production"


@functools.lru_cache()
def get_settings() -> AppSettings:
    return get_app_settings()

@functools.lru_cache()
def get_app_settings() -> AppSettings:
    return AppSettings()


class MongoSettings(BaseSettings):
    """MongoDB settings loaded from environment variables or .env files."""

    uri: str = "mongodb://localhost:27017"
    db: str = "media_intelligence"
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

    azure_endpoint: str = "https://heavy.openai.azure.com/"
    azure_api_key: str = "<api-key>"
    azure_api_version: str = "2024-12-01-preview"
    azure_deployment: str = "gpt-4.1"
    max_completion_tokens: int = 16384
    temperature: float | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None

    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

@functools.lru_cache()
def get_llm_settings() -> LLMSettings:
    return LLMSettings()


class TopicClassifierSettings(BaseSettings):
    """Topic classifier defaults and thresholds."""

    model_name: str = "all-MiniLM-L6-v2"
    primary_threshold: float = 0.28
    secondary_threshold: float = 0.22
    drop_margin: float = 0.15
    max_labels: int = 3
    body_char_limit: int = 512

    model_config = SettingsConfigDict(
        env_prefix="TOPIC_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

@functools.lru_cache()
def get_topic_classifier_settings() -> TopicClassifierSettings:
    return TopicClassifierSettings()


class SummarizerSettings(BaseSettings):
    """Summarizer strategy configuration for LLM-based abstractive summaries."""

    max_summary_tokens: int = 150
    summary_style: str = "bullet"

    model_config = SettingsConfigDict(
        env_prefix="SUMMARIZER_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

@functools.lru_cache()
def get_summarizer_settings() -> SummarizerSettings:
    return SummarizerSettings()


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
def get_embedding_settings() -> EmbeddingSettings:
    return EmbeddingSettings()