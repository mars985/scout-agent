"""Reads settings from the environment (and .env) in one place."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    adzuna_app_id: str
    adzuna_app_key: str
    llm_model: str
    llm_fallback_model: str | None  # used when llm_model keeps failing; optional


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


def load_settings() -> Settings:
    return Settings(
        adzuna_app_id=_require("ADZUNA_APP_ID"),
        adzuna_app_key=_require("ADZUNA_APP_KEY"),
        llm_model=os.getenv("LLM_MODEL", "google_genai:gemini-3.5-flash-lite"),
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", "").strip() or None,
    )
