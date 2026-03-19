import functools

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env files."""

    prod: bool = False

    key_example: str = "example"
    logging_level: str = "info"
    feed_timeout_seconds: float = 8.0

    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=(".env", "env.prod"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )


class LLMSettings(BaseSettings):
    """LLM settings loaded from environment variables or .env files."""

    llm_azure_endpoint: str = "https://heavy.openai.azure.com/"
    llm_azure_api_key: str = "<api-key>"  # TODO: Add API key to .env
    llm_azure_api_version: str = "2024-12-01-preview"
    llm_azure_deployment: str = "gpt-4.1"  # gpt-5.2 / gpt-4o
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
def get_settings() -> Settings:
    return Settings()


@functools.lru_cache()
def get_llm_settings() -> LLMSettings:
    return LLMSettings()


@functools.lru_cache()
def get_topic_classifier_settings() -> TopicClassifierSettings:
    return TopicClassifierSettings()


def initialize_app() -> None:
    get_settings()
