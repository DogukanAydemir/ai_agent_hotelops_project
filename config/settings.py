"""Centralized application settings for HotelOps Agent."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Final

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_DIR: Final[Path] = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env` files."""

    model_config = SettingsConfigDict(
        env_file=(str(APP_DIR.parent / ".env"), str(APP_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GEMINI_API_KEY: str = ""
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_TRACING: bool = False
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGSMITH_AGENT_ID: str = ""
    LANGSMITH_AGENT_ENVIRONMENT: str = ""
    LANGSMITH_PROJECT: str = "HotelOps-Agent"

    GEMINI_CHAT_MODEL: str = "gemini-3.6-flash"
    GEMINI_FALLBACK_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_EMBEDDING_MODEL: str = "models/gemini-embedding-001"

    SQLITE_DB_PATH: Path = APP_DIR / "data" / "hotelops.db"
    CHROMA_PERSIST_DIR: Path = APP_DIR / "data" / "chroma_db"

    MAX_AGENT_ITERATIONS: int = Field(default=6, ge=1, le=25)
    MAX_REFLECTION_RETRIES: int = Field(default=2, ge=0, le=5)

    ADMIN_DEMO_USERNAME: str = "demo"
    ADMIN_DEMO_PASSWORD: str = "demo"
    SHOW_ADMIN_DEMO_HINT: bool = True

    @field_validator("SQLITE_DB_PATH", "CHROMA_PERSIST_DIR", mode="before")
    @classmethod
    def _normalize_app_path(cls, value: str | Path) -> Path:
        """Resolve relative paths under `App/`, stripping an optional leading `App` segment."""
        path = Path(value)
        if not path.is_absolute():
            parts = path.parts
            if parts and parts[0].lower() == "app":
                path = Path(*parts[1:]) if len(parts) > 1 else Path(".")
            path = APP_DIR / path
        return path.resolve()

    @property
    def has_gemini_api_key(self) -> bool:
        """Return True when a non-placeholder Gemini API key is configured."""
        key = self.GEMINI_API_KEY.strip()
        return bool(key) and key != "your_gemini_api_key_here"

    def configure_langsmith_env(self) -> None:
        """Propagate LangSmith environment variables when tracing and key are enabled."""
        if not self.LANGSMITH_TRACING:
            return
        api_key = self.LANGSMITH_API_KEY.strip()
        if not api_key or api_key == "your_langsmith_api_key_here":
            return
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
        endpoint = self.LANGSMITH_ENDPOINT.strip()
        if endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = endpoint

        agent_id = self.LANGSMITH_AGENT_ID.strip()
        if agent_id:
            os.environ["LANGSMITH_AGENT_ID"] = agent_id
            agent_env = self.LANGSMITH_AGENT_ENVIRONMENT.strip()
            if agent_env:
                os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = agent_env
            for legacy_var in ("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT", "LANGCHAIN_SESSION"):
                os.environ.pop(legacy_var, None)
        else:
            os.environ["LANGSMITH_PROJECT"] = self.LANGSMITH_PROJECT


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton `Settings` instance."""
    return Settings()
