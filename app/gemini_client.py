"""Gemini structured-JSON advisory service grounded strictly in measured Open-Meteo data."""

import asyncio
from collections.abc import Sequence
import logging
from typing import Any

from google import genai
from google.genai import types
from pydantic import ValidationError

from app.schemas import (
    AirQualityMeasurement,
    GeminiAdvisoryOutput,
    HouseholdProfile,
    LocationInfo,
    StrictGeminiAdvisoryOutput,
)

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """You are the Urban Air Quality Assistant for households in Indian cities.
Your job is to turn measured air quality data and a household profile into practical, actionable,
science-grounded guidance in strict JSON format.

CRITICAL RULES:
1. NEVER generate, invent, estimate, or alter AQI, PM2.5, or PM10 values. The API returns measured
   Open-Meteo data separately. Do not include extra JSON keys such as aqi, pm2_5, or pm10.
2. Tailor every recommendation to the Indian urban context (e.g., morning inversion, afternoon mixing,
   evening traffic peaks, N95/FFP2 masks, wet mopping vs dry sweeping, indoor smoke/incense avoidance,
   metro/bus/carpool/EV/cycling options) and the specific household profile.
3. For EVERY action across morning_actions, afternoon_actions, evening_actions, indoor_tips, and
   sustainable_alternatives, provide:
   - "action": specific, practical step
   - "why": clear explanation of the direct health impact (e.g., reduced PM2.5 inhalation) or
     emission impact (e.g., avoided tailpipe NOx/PM2.5)
   - "impact_type": one of "health", "emission", or "both"
4. Return ONLY valid JSON matching the requested schema."""


class GeminiConfigurationError(Exception):
    """Raised when GEMINI_API_KEY is not configured."""


class GeminiUpstreamError(Exception):
    """Raised when Gemini fails or produces invalid structured output."""


def build_advisory_prompt(
    location: LocationInfo,
    air_quality: AirQualityMeasurement,
    profile: HouseholdProfile,
) -> str:
    """Construct a deterministic prompt containing measured Open-Meteo data and household profile."""
    state_part = f", {location.state}" if location.state else ""
    eu_aqi_part = (
        f"\n- Measured European AQI: {air_quality.european_aqi}"
        if air_quality.european_aqi is not None
        else ""
    )
    return (
        "Generate a personalized daily air quality advisory for this Indian household.\n\n"
        f"Measured Open-Meteo Air Quality Data (Authoritative - do not alter):\n"
        f"- City: {location.city}{state_part}, {location.country}\n"
        f"- Coordinates: {location.latitude:.4f}, {location.longitude:.4f}\n"
        f"- Measured At ({location.timezone}): {air_quality.measured_at}\n"
        f"- Measured US AQI: {air_quality.aqi} ({air_quality.aqi_level_label})\n"
        f"- Level Summary: {air_quality.aqi_level_summary}{eu_aqi_part}\n"
        f"- Measured PM2.5: {air_quality.pm2_5} {air_quality.pm2_5_unit}\n"
        f"- Measured PM10: {air_quality.pm10} {air_quality.pm10_unit}\n\n"
        "Household Profile:\n"
        f"- Kids at home: {'Yes' if profile.kids else 'No'}\n"
        f"- Seniors (60+) at home: {'Yes' if profile.seniors else 'No'}\n"
        f"- Respiratory condition (asthma/COPD/allergies): "
        f"{'Yes' if profile.respiratory_condition else 'No'}\n"
        f"- Primary commute mode: {profile.commute_mode.value}\n"
        f"- Indoor HEPA air purifier available: {'Yes' if profile.purifier else 'No'}\n\n"
        "Provide:\n"
        "- verdict: concise overall risk verdict for this household today\n"
        "- morning_actions: 2-3 actions for 6 AM - 11 AM (account for morning inversion/school & office commute)\n"
        "- afternoon_actions: 2-3 actions for 12 PM - 4 PM (ventilation/errands based on AQI level)\n"
        "- evening_actions: 2-3 actions for 5 PM - 10 PM (evening rush hour/cooking/indoor prep)\n"
        "- indoor_tips: 2-3 household air protection steps tailored to purifier availability and vulnerable members\n"
        "- sustainable_alternatives: 2-3 emission-reducing commute or household choices tailored to their commute mode\n"
    )


def _redact_secret(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _is_retryable_model_fallback_error(exc: Exception) -> bool:
    """Return True if the error indicates HTTP 503 or 429 from the upstream model."""
    for attr in ("code", "status_code"):
        if getattr(exc, attr, None) in (429, 503):
            return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) in (429, 503):
        return True
    lowered = str(exc).lower()
    return any(token in lowered for token in ("503", "429", "unavailable", "resource_exhausted"))


class GeminiAdvisoryService:
    """Calls Gemini with structured JSON output, timeout, and fallback model chain."""

    def __init__(
        self,
        api_key: str | None,
        model_name: str = "gemini-3.8-flash",
        fallback_models: Sequence[str] = (),
        timeout_seconds: float = 25.0,
        http_timeout_ms: int = 12000,
        max_attempts: int = 2,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else None
        self._model_name = model_name
        self._fallback_models = [
            m.strip() for m in fallback_models if m and m.strip() and m.strip() != model_name
        ]
        self._timeout_seconds = timeout_seconds
        self._http_timeout_ms = max(10000, http_timeout_ms)
        self._max_attempts = max_attempts
        self._client = client

    @property
    def model_name(self) -> str:
        """Return the configured primary Gemini model identifier."""
        return self._model_name

    @property
    def fallback_models(self) -> list[str]:
        """Return configured fallback Gemini model identifiers."""
        return list(self._fallback_models)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in the environment to generate advisories."
            )
        self._client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(
                timeout=self._http_timeout_ms,
                retry_options=types.HttpRetryOptions(
                    attempts=self._max_attempts,
                    initial_delay=0.5,
                    max_delay=1.5,
                    exp_base=2.0,
                ),
            ),
        )
        return self._client

    async def _generate_for_model(
        self,
        client: Any,
        model_id: str,
        prompt: str,
    ) -> GeminiAdvisoryOutput:
        response = await client.aio.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=GeminiAdvisoryOutput,
            ),
        )
        raw_text = getattr(response, "text", None)
        if not raw_text or not isinstance(raw_text, str):
            logger.error(
                "Gemini returned empty response (model=%s, error_class=EmptyResponse)",
                model_id,
            )
            raise GeminiUpstreamError("Gemini returned an empty response.")

        try:
            strict_validated = StrictGeminiAdvisoryOutput.model_validate_json(raw_text)
            return GeminiAdvisoryOutput.model_validate(strict_validated.model_dump())
        except ValidationError as exc:
            logger.error(
                "Gemini response failed strict schema validation (model=%s, error_class=%s)",
                model_id,
                type(exc).__name__,
            )
            raise GeminiUpstreamError(
                f"Gemini returned JSON that failed strict schema validation: {exc}"
            ) from exc

    async def _generate_with_model_chain(self, client: Any, prompt: str) -> GeminiAdvisoryOutput:
        candidates = [self._model_name, *self._fallback_models]
        last_exc: Exception | None = None

        for idx, model_id in enumerate(candidates):
            try:
                return await self._generate_for_model(client, model_id, prompt)
            except GeminiUpstreamError as exc:
                last_exc = exc
                raise
            except Exception as exc:
                last_exc = exc
                safe_msg = _redact_secret(str(exc), self._api_key)
                logger.error(
                    "Gemini API call failed (model=%s, error_class=%s): %s",
                    model_id,
                    type(exc).__name__,
                    safe_msg,
                )
                has_next = idx < len(candidates) - 1
                if has_next and _is_retryable_model_fallback_error(exc):
                    logger.warning(
                        "Trying Gemini fallback model (failed_model=%s, next_model=%s, error_class=%s)",
                        model_id,
                        candidates[idx + 1],
                        type(exc).__name__,
                    )
                    continue
                raise GeminiUpstreamError(f"Gemini advisory generation failed: {safe_msg}") from exc

        raise GeminiUpstreamError("Gemini advisory generation failed across all models.") from last_exc

    async def generate_advisory(
        self,
        location: LocationInfo,
        air_quality: AirQualityMeasurement,
        profile: HouseholdProfile,
    ) -> GeminiAdvisoryOutput:
        """Call Gemini within an overall timeout and return strictly validated advisory JSON."""
        try:
            client = self._get_client()
        except GeminiConfigurationError as exc:
            logger.error(
                "Gemini advisory failed (model=%s, error_class=%s)",
                self._model_name,
                type(exc).__name__,
            )
            raise

        prompt = build_advisory_prompt(location, air_quality, profile)

        try:
            return await asyncio.wait_for(
                self._generate_with_model_chain(client, prompt),
                timeout=self._timeout_seconds,
            )
        except TimeoutError as exc:
            logger.error(
                "Gemini advisory timed out after %.1fs (model=%s, error_class=%s)",
                self._timeout_seconds,
                self._model_name,
                type(exc).__name__,
            )
            raise GeminiUpstreamError("Gemini advisory generation timed out.") from exc
