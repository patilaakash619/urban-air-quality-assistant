"""Unit tests for Gemini advisory service and strict schema enforcement."""

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

import pytest

from app.config import Settings
from app.fallback import build_fallback_advisory
from app.gemini_client import (
    GeminiAdvisoryService,
    GeminiConfigurationError,
    GeminiUpstreamError,
    build_advisory_prompt,
)
from app.schemas import (
    AQICategory,
    AirQualityMeasurement,
    CommuteMode,
    GeminiAdvisoryOutput,
    HouseholdProfile,
    LocationInfo,
)


class _FakeModels:
    def __init__(self, text: str) -> None:
        self._text = text
        self.last_kwargs: dict[str, Any] = {}

    async def generate_content(self, **kwargs: Any) -> SimpleNamespace:
        self.last_kwargs = kwargs
        return SimpleNamespace(text=self._text)


class _FakeGenAIClient:
    def __init__(self, text: str) -> None:
        self.models = _FakeModels(text)
        self.aio = SimpleNamespace(models=self.models)


def _sample_location_and_aq() -> tuple[LocationInfo, AirQualityMeasurement, HouseholdProfile]:
    location = LocationInfo(
        city="Delhi",
        state="Delhi",
        latitude=28.65195,
        longitude=77.23149,
    )
    aq = AirQualityMeasurement(
        aqi=245,
        aqi_level_label=AQICategory.VERY_UNHEALTHY,
        aqi_level_number=5,
        aqi_level_summary="Health alert: elevated risk.",
        european_aqi=112,
        pm2_5=118.2,
        pm10=185.4,
        measured_at="2026-11-27T21:00",
    )
    profile = HouseholdProfile(
        kids=True,
        seniors=False,
        respiratory_condition=True,
        commute_mode=CommuteMode.TWO_WHEELER,
        purifier=True,
    )
    return location, aq, profile


async def test_gemini_generates_strict_validated_json(valid_gemini_advisory_json: str) -> None:
    location, aq, profile = _sample_location_and_aq()
    fake_client = _FakeGenAIClient(valid_gemini_advisory_json)
    service = GeminiAdvisoryService(api_key="test-key", client=fake_client)

    result = await service.generate_advisory(location, aq, profile)

    assert result.verdict.startswith("Air quality is Very Unhealthy")
    assert result.morning_actions[0].why
    assert result.sustainable_alternatives[0].impact_type == "emission"
    sent_prompt = fake_client.models.last_kwargs["contents"]
    assert "Measured US AQI: 245" in sent_prompt
    assert "Measured PM2.5: 118.2" in sent_prompt
    assert "two_wheeler" in sent_prompt


async def test_gemini_rejects_injected_aqi_fields(valid_gemini_advisory_dict: dict[str, Any]) -> None:
    location, aq, profile = _sample_location_and_aq()
    tampered = dict(valid_gemini_advisory_dict)
    tampered["aqi"] = 42  # LLM must never supply AQI values
    fake_client = _FakeGenAIClient(json.dumps(tampered))
    service = GeminiAdvisoryService(api_key="test-key", client=fake_client)

    with pytest.raises(GeminiUpstreamError):
        await service.generate_advisory(location, aq, profile)


async def test_gemini_rejects_missing_why_field(valid_gemini_advisory_dict: dict[str, Any]) -> None:
    location, aq, profile = _sample_location_and_aq()
    broken = dict(valid_gemini_advisory_dict)
    broken["morning_actions"] = [{"action": "Wear an N95 mask outdoors", "impact_type": "health"}]
    fake_client = _FakeGenAIClient(json.dumps(broken))
    service = GeminiAdvisoryService(api_key="test-key", client=fake_client)

    with pytest.raises(GeminiUpstreamError):
        await service.generate_advisory(location, aq, profile)


async def test_gemini_missing_api_key_raises_configuration_error() -> None:
    location, aq, profile = _sample_location_and_aq()
    service = GeminiAdvisoryService(api_key=None)

    with pytest.raises(GeminiConfigurationError):
        await service.generate_advisory(location, aq, profile)


def test_build_advisory_prompt_includes_all_household_fields() -> None:
    location, aq, profile = _sample_location_and_aq()
    prompt = build_advisory_prompt(location, aq, profile)
    assert "Kids at home: Yes" in prompt
    assert "Seniors (60+) at home: No" in prompt
    assert "Respiratory condition (asthma/COPD/allergies): Yes" in prompt
    assert "Primary commute mode: two_wheeler" in prompt
    assert "Indoor HEPA air purifier available: Yes" in prompt


def _contains_key_recursive(node: Any, target_key: str) -> bool:
    if isinstance(node, dict):
        if target_key in node:
            return True
        return any(_contains_key_recursive(value, target_key) for value in node.values())
    if isinstance(node, list):
        return any(_contains_key_recursive(item, target_key) for item in node)
    return False


def test_gemini_response_schema_has_no_additional_properties() -> None:
    schema = GeminiAdvisoryOutput.model_json_schema()
    assert not _contains_key_recursive(schema, "additionalProperties")


async def test_gemini_rejects_extra_key_inside_nested_action(
    valid_gemini_advisory_dict: dict[str, Any],
) -> None:
    location, aq, profile = _sample_location_and_aq()
    tampered = dict(valid_gemini_advisory_dict)
    tampered["morning_actions"] = [
        {
            "action": "Wear an N95 mask outdoors",
            "why": "Filters fine PM2.5 particles during peak morning traffic.",
            "impact_type": "health",
            "aqi": 99,
        }
    ]
    fake_client = _FakeGenAIClient(json.dumps(tampered))
    service = GeminiAdvisoryService(api_key="test-key", client=fake_client)

    with pytest.raises(GeminiUpstreamError):
        await service.generate_advisory(location, aq, profile)


def test_fallback_advisory_covers_all_sections_and_profiles() -> None:
    location, aq, profile = _sample_location_and_aq()
    fallback = build_fallback_advisory(location, aq, profile)
    assert "Very Unhealthy" in fallback.verdict
    assert "US AQI 245" in fallback.verdict
    assert fallback.morning_actions[0].why
    assert fallback.afternoon_actions[0].why
    assert fallback.evening_actions[0].why
    assert fallback.indoor_tips[0].why
    assert fallback.sustainable_alternatives[0].why


def test_gemini_model_default_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    default_settings = Settings(_env_file=None)
    assert default_settings.gemini_model == "gemini-3.8-flash"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash-custom")
    overridden_settings = Settings(_env_file=None)
    assert overridden_settings.gemini_model == "gemini-3.8-flash-custom"


async def test_gemini_structured_json_config_uses_configured_model(
    valid_gemini_advisory_json: str,
) -> None:
    location, aq, profile = _sample_location_and_aq()
    fake_client = _FakeGenAIClient(valid_gemini_advisory_json)
    service = GeminiAdvisoryService(api_key="test-key", client=fake_client)

    parsed = await service.generate_advisory(location, aq, profile)
    assert isinstance(parsed, GeminiAdvisoryOutput)
    assert fake_client.models.last_kwargs["model"] == "gemini-3.8-flash"
    cfg = fake_client.models.last_kwargs["config"]
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is GeminiAdvisoryOutput


async def test_gemini_failure_logs_model_and_error_class_without_api_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    location, aq, profile = _sample_location_and_aq()
    secret_key = "super-secret-api-key-999"

    async def _boom(**_: Any) -> Any:
        raise ValueError(f"404 model not found using key {secret_key}")

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=_boom))
    )
    service = GeminiAdvisoryService(
        api_key=secret_key,
        model_name="gemini-3.8-flash",
        client=fake_client,
    )

    with pytest.raises(GeminiUpstreamError):
        await service.generate_advisory(location, aq, profile)

    assert "model=gemini-3.8-flash" in caplog.text
    assert "error_class=ValueError" in caplog.text
    assert secret_key not in caplog.text


@pytest.mark.parametrize(
    ("commute_mode", "required_terms", "forbidden_terms"),
    [
        (CommuteMode.CAR, ["cabin", "recircul", "filter"], []),
        (CommuteMode.TWO_WHEELER, ["n95", "idling"], ["cabin"]),
        (CommuteMode.PUBLIC_TRANSIT, ["metro-station", "mask"], ["cabin", "recircul"]),
        (CommuteMode.WALK, ["low-traffic"], ["cabin"]),
        (CommuteMode.CYCLE, ["low-traffic"], ["cabin"]),
        (CommuteMode.WORK_FROM_HOME, ["indoor"], ["cabin"]),
    ],
)
def test_fallback_advisory_is_commute_aware(
    commute_mode: CommuteMode,
    required_terms: list[str],
    forbidden_terms: list[str],
) -> None:
    location, aq, base_profile = _sample_location_and_aq()
    profile = HouseholdProfile(
        kids=base_profile.kids,
        seniors=base_profile.seniors,
        respiratory_condition=base_profile.respiratory_condition,
        commute_mode=commute_mode,
        purifier=base_profile.purifier,
    )
    fallback = build_fallback_advisory(location, aq, profile)
    full_text = json.dumps(fallback.model_dump()).lower()

    for term in required_terms:
        assert term in full_text, f"Expected '{term}' for {commute_mode}"
    for forbidden in forbidden_terms:
        assert forbidden not in full_text, f"Forbidden '{forbidden}' found for {commute_mode}"


def test_gemini_fallback_models_setting_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_FALLBACK_MODELS", raising=False)
    default_settings = Settings(_env_file=None)
    assert default_settings.fallback_model_list == []

    monkeypatch.setenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-2.5-flash-lite, gemini-3.8-flash , gemini-3.0-flash, gemini-2.5-flash-lite",
    )
    overridden = Settings(_env_file=None)
    assert overridden.fallback_model_list == ["gemini-2.5-flash-lite", "gemini-3.0-flash"]


def test_gemini_client_configures_http_timeout_and_two_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_client_ctor(**kwargs: Any) -> str:
        captured.update(kwargs)
        return "client-instance"

    monkeypatch.setattr("app.gemini_client.genai.Client", fake_client_ctor)
    service = GeminiAdvisoryService(
        api_key="test-key",
        http_timeout_ms=12000,
        max_attempts=2,
    )
    client = service._get_client()
    assert client == "client-instance"
    http_options = captured["http_options"]
    assert http_options.timeout == 12000
    assert http_options.retry_options.attempts == 2


@pytest.mark.parametrize(
    ("raw_ms", "expected_ms"),
    [
        (8000, 10000),
        (1, 10000),
        (0, 10000),
        (-500, 10000),
        (10000, 10000),
        (15000, 15000),
    ],
)
def test_settings_clamps_gemini_http_timeout_ms_below_10000(
    monkeypatch: pytest.MonkeyPatch,
    raw_ms: int,
    expected_ms: int,
) -> None:
    monkeypatch.delenv("GEMINI_HTTP_TIMEOUT_MS", raising=False)
    monkeypatch.delenv("GEMINI_TIMEOUT_SECONDS", raising=False)
    defaults = Settings(_env_file=None)
    assert defaults.gemini_http_timeout_ms == 12000
    assert defaults.gemini_timeout_seconds == 25.0

    monkeypatch.setenv("GEMINI_HTTP_TIMEOUT_MS", str(raw_ms))
    configured = Settings(_env_file=None)
    assert configured.gemini_http_timeout_ms == expected_ms


async def test_gemini_timeout_raises_within_limit(caplog: pytest.LogCaptureFixture) -> None:
    location, aq, profile = _sample_location_and_aq()

    async def _slow_generate_content(**_: Any) -> Any:
        await asyncio.sleep(2.0)
        return SimpleNamespace(text="{}")

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=_slow_generate_content))
    )
    service = GeminiAdvisoryService(
        api_key="test-key",
        timeout_seconds=0.05,
        client=fake_client,
    )

    started = time.monotonic()
    with pytest.raises(GeminiUpstreamError, match="timed out"):
        await service.generate_advisory(location, aq, profile)
    elapsed = time.monotonic() - started

    assert elapsed < 0.5
    assert "error_class=TimeoutError" in caplog.text


async def test_gemini_503_primary_then_fallback_model_succeeds(
    valid_gemini_advisory_json: str,
) -> None:
    location, aq, profile = _sample_location_and_aq()
    attempted_models: list[str] = []

    async def _generate_content(*, model: str, **_: Any) -> Any:
        attempted_models.append(model)
        if model == "gemini-3.8-flash":
            exc = RuntimeError("503 UNAVAILABLE: high demand")
            exc.code = 503  # type: ignore[attr-defined]
            raise exc
        return SimpleNamespace(text=valid_gemini_advisory_json)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))
    )
    service = GeminiAdvisoryService(
        api_key="test-key",
        model_name="gemini-3.8-flash",
        fallback_models=["gemini-fallback-1"],
        client=fake_client,
    )

    result = await service.generate_advisory(location, aq, profile)
    assert attempted_models == ["gemini-3.8-flash", "gemini-fallback-1"]
    assert result.verdict.startswith("Air quality is Very Unhealthy")


async def test_gemini_429_primary_then_fallback_model_succeeds(
    valid_gemini_advisory_json: str,
) -> None:
    location, aq, profile = _sample_location_and_aq()
    attempted_models: list[str] = []

    async def _generate_content(*, model: str, **_: Any) -> Any:
        attempted_models.append(model)
        if model == "gemini-3.8-flash":
            exc = RuntimeError("429 RESOURCE_EXHAUSTED")
            exc.status_code = 429  # type: ignore[attr-defined]
            raise exc
        return SimpleNamespace(text=valid_gemini_advisory_json)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))
    )
    service = GeminiAdvisoryService(
        api_key="test-key",
        model_name="gemini-3.8-flash",
        fallback_models=["gemini-fallback-1"],
        client=fake_client,
    )

    result = await service.generate_advisory(location, aq, profile)
    assert attempted_models == ["gemini-3.8-flash", "gemini-fallback-1"]
    assert result.morning_actions[0].why
