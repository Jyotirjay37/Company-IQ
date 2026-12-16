"""Application configuration and runtime settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass
class Settings:
    """Mutable runtime settings loaded from environment variables."""

    master_csv_path: Path = field(
        default_factory=lambda: BASE_DIR / os.getenv("MASTER_CSV_PATH", "data/master_companies.csv")
    )
    sqlite_db_path: Path = field(
        default_factory=lambda: BASE_DIR / os.getenv("SQLITE_DB_PATH", "data/companies.db")
    )
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", "").strip())
    serper_api_key: str = field(default_factory=lambda: os.getenv("SERPER_API_KEY", "").strip())

    def active_search_provider(self) -> str:
        """Return the highest-priority configured web search provider."""
        if self.tavily_api_key:
            return "tavily"
        if self.serper_api_key:
            return "serper"
        if self.gemini_api_key:
            return "gemini_google_search"
        return "duckduckgo"

    def active_llm_provider(self) -> str:
        """Return the active LLM provider, or deterministic fallback."""
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "built-in-nlp"


settings = Settings()
