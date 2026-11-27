"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Urban Air Quality Assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Urban Air Quality Assistant"
    app_version: str = "1.0.0"

    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.8-flash", alias="GEMINI_MODEL")
    gemini_fallback_models: str = Field(default="", alias="GEMINI_FALLBACK_MODELS")
    gemini_timeout_seconds: float = Field(default=25.0, gt=0, alias="GEMINI_TIMEOUT_SECONDS")
    gemini_http_timeout_ms: int = Field(default=12000, alias="GEMINI_HTTP_TIMEOUT_MS")
    gemini_max_attempts: int = Field(default=2, ge=1, alias="GEMINI_MAX_ATTEMPTS")

    @field_validator("gemini_http_timeout_ms")
    @classmethod
    def clamp_gemini_http_timeout_ms(cls, value: int) -> int:
        """Enforce Gemini's minimum 10,000 ms (10s) HTTP deadline."""
        return max(10000, value)

    open_meteo_geocoding_url: str = "https://geocoding-api.open-meteo.com/v1/search"
    open_meteo_air_quality_url: str = "https://air-quality-api.open-meteo.com/v1/air-quality"

    aqi_cache_ttl_seconds: int = Field(default=600, ge=1)
    advisory_cache_ttl_seconds: int = Field(default=600, ge=1, alias="ADVISORY_CACHE_TTL_SECONDS")
    geocoding_cache_ttl_seconds: int = Field(default=86400, ge=1)

    rate_limit_requests: int = Field(default=30, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    http_timeout_seconds: float = Field(default=10.0, gt=0)
    trust_proxy_headers: bool = True

    @property
    def fallback_model_list(self) -> list[str]:
        """Parse comma-separated fallback model IDs while preserving order and removing duplicates."""
        seen: set[str] = {self.gemini_model.strip()}
        models: list[str] = []
        for raw in self.gemini_fallback_models.split(","):
            candidate = raw.strip()
            if candidate and candidate not in seen:
                seen.add(candidate)
                models.append(candidate)
        return models


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
