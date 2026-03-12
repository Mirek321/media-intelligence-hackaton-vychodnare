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


@functools.lru_cache()
def get_settings() -> Settings:
    return Settings()


def initialize_app() -> None:
    get_settings()
