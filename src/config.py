import functools
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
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
        """Return True when running in production mode."""
        return self.env.lower() == "production"


@functools.lru_cache()
def get_app_settings() -> AppSettings:
    """Return cached application settings."""
    return AppSettings()

def get_settings() -> AppSettings:
    """Alias for get_app_settings to simplify imports."""
    return get_app_settings()


class MongoSettings(BaseSettings):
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
    """Return cached MongoDB settings."""
    return MongoSettings()


class LLMSettings(BaseSettings):
    azure_endpoint: str = "https://heavy.openai.azure.com/"
    azure_api_key: str | None = None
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
    """Return cached LLM client settings."""
    return LLMSettings()


class TopicClassifierSettings(BaseSettings):
    model_name: str = "all-MiniLM-L6-v2"
    primary_threshold: float = 0.23
    secondary_threshold: float = 0.18
    drop_margin: float = 0.15
    max_labels: int = 3
    body_char_limit: int = 1024
    fallback_threshold: float = 0.12
 
    model_config = SettingsConfigDict(
        env_prefix="TOPIC_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

@functools.lru_cache()
def get_topic_classifier_settings() -> TopicClassifierSettings:
    """Return cached topic classifier settings."""
    return TopicClassifierSettings()


class SummarizerSettings(BaseSettings):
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
    """Return cached summarizer settings."""
    return SummarizerSettings()


class EmbeddingSettings(BaseSettings):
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
    """Return cached embedding settings."""
    return EmbeddingSettings()