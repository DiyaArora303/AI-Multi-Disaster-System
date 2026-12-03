"""Centralized, fail-fast environment configuration for DRISHTI.AI Backend."""

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Discover .env files (ENV_FILE override -> repo root .env -> src/backend/.env)
_BACKEND_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BACKEND_DIR.parent.parent

_explicit_env = os.getenv("ENV_FILE")
if _explicit_env:
    load_dotenv(_explicit_env, override=False)
else:
    for _candidate in (_REPO_ROOT / ".env", _BACKEND_DIR / ".env"):
        if _candidate.is_file():
            load_dotenv(_candidate, override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="ignore",
        case_sensitive=True,
    )

    OPENWEATHER_API_KEY: str = Field(..., min_length=1)
    GEMINI_API_KEY: str = Field(..., min_length=1)
    SMTP_USER: str = Field(..., min_length=1)
    SMTP_PASSWORD: str = Field(..., min_length=1)
    SMTP_HOST: str = Field(..., min_length=1)
    SMTP_PORT: int = Field(..., ge=1, le=65535)
    ALERT_RECIPIENTS: str = Field(..., min_length=3)
    ADMIN_API_KEY: str = Field(..., min_length=1)
    ALLOWED_ORIGINS: str = Field(default="http://localhost:5173")

    @field_validator(
        "OPENWEATHER_API_KEY",
        "GEMINI_API_KEY",
        "SMTP_USER",
        "SMTP_PASSWORD",
        "SMTP_HOST",
        "ALERT_RECIPIENTS",
        "ADMIN_API_KEY",
    )
    @classmethod
    def _must_not_be_blank(cls, value: str, info) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} must not be empty")
        return cleaned

    @property
    def alert_recipients_list(self) -> List[str]:
        recipients = [
            addr.strip()
            for addr in self.ALERT_RECIPIENTS.split(",")
            if addr.strip()
        ]
        if not recipients:
            raise RuntimeError(
                "ALERT_RECIPIENTS must contain at least one recipient email address."
            )
        for addr in recipients:
            if "@" not in addr or "." not in addr.split("@")[-1]:
                raise RuntimeError(
                    f"Invalid email address in ALERT_RECIPIENTS: {addr!r}"
                )
        return recipients

    @property
    def allowed_origins_list(self) -> List[str]:
        origins = [
            origin.strip()
            for origin in self.ALLOWED_ORIGINS.split(",")
            if origin.strip()
        ]
        if not origins:
            return ["http://localhost:5173"]
        if "*" in origins:
            raise RuntimeError(
                "Wildcard '*' is not permitted in ALLOWED_ORIGINS; specify explicit origins."
            )
        return origins


def load_settings() -> Settings:
    """Load and validate required environment settings at startup."""
    try:
        cfg = Settings()
        # Trigger property validations eagerly so invalid lists fail at startup
        _ = cfg.alert_recipients_list
        _ = cfg.allowed_origins_list
        return cfg
    except ValidationError as exc:
        missing_or_invalid = [
            f"{'.'.join(str(loc) for loc in err['loc'])} ({err['msg']})"
            for err in exc.errors()
        ]
        raise RuntimeError(
            "Startup aborted — missing or invalid required environment variables: "
            + ", ".join(missing_or_invalid)
            + ". Copy .env.example to .env and populate all required values."
        ) from exc


settings = load_settings()
