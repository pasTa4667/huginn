from functools import lru_cache

from pydantic import PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from the environment (and `.env` if present)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: PostgresDsn = PostgresDsn(
        "postgresql+psycopg://kobalos:kobalos@localhost:5432/kobalos"
    )
    db_echo: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
