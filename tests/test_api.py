"""Integration tests for FastAPI endpoints, validation, rate limiting, and accessible UI."""

import asyncio
import time
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import httpx

from app.cache import AsyncTTLCache
from app.config import Settings
from app.gemini_client import GeminiAdvisoryService
from app.main import create_app
from app.open_meteo import OpenMeteoClient
from app.schemas import AirQualityMeasurement, LocationInfo


def _build_test_app(
    geocoding_payload: dict[str, Any],
    air_quality_payload: dict[str, Any],
    gemini_json: str | None,
    rate_limit_requests: int = 30,
) -> tuple[Any, dict[str, int]]:
    calls = {"geocode": 0, "aqi": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            calls["geocode"] += 1
            return httpx.Response(200, json=geocoding_payload)
        if "air-quality-api.open-meteo.com" in str(request.url):
            calls["aqi"] += 1
            return httpx.Response(200, json=air_quality_payload)
        return httpx.Response(404)

    settings = Settings(
        GEMINI_API_KEY="test-key" if gemini_json is not None else None,
        aqi_cache_ttl_seconds=600,
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_seconds=60,
    )
    app = create_app(settings=settings)

    async def setup_mock_clients(client: TestClient) -> None:
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app.state.http_client = mock_http
        app.state.open_meteo_client = OpenMeteoClient(
            http_client=mock_http,
            geocoding_url=settings.open_meteo_geocoding_url,
            air_quality_url=settings.open_meteo_air_quality_url,
            aqi_cache=AsyncTTLCache[AirQualityMeasurement](ttl_seconds=600),
            geocoding_cache=AsyncTTLCache[LocationInfo](ttl_seconds=86400),
        )
        if gemini_json is not None:
            fake_genai = SimpleNamespace(
                aio=SimpleNamespace(
                    models=SimpleNamespace(
                        generate_content=lambda **_: _async_return(SimpleNamespace(text=gemini_json))
                    )
                )
            )
            app.state.gemini_service = GeminiAdvisoryService(
                api_key="test-key", client=fake_genai
            )

    app._setup_mock_clients = setup_mock_clients  # type: ignore[attr-defined]
    return app, calls


async def _async_return(value: Any) -> Any:
    return value


def test_health_and_accessible_ui(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    valid_gemini_advisory_json: str,
) -> None:
    app, _ = _build_test_app(
        delhi_geocoding_payload, delhi_air_quality_payload, valid_gemini_advisory_json
    )
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["aqi_cache_ttl_seconds"] == 600

        ui = client.get("/")
        assert ui.status_code == 200
        html = ui.text
        assert "Urban Air Quality Assistant" in html
        assert 'class="skip-link"' in html
        assert 'aria-live="polite"' in html
        assert 'role="tablist"' in html
        assert 'role="tabpanel"' in html
        assert "1. Good (0–50)" in html
        assert "5. Very Unhealthy (201–300)" in html


def test_advise_endpoint_uses_live_then_cached_open_meteo_and_never_llm_aqi(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    valid_gemini_advisory_json: str,
) -> None:
    app, calls = _build_test_app(
        delhi_geocoding_payload, delhi_air_quality_payload, valid_gemini_advisory_json
    )
    with TestClient(app) as client:
        client.portal.call(app._setup_mock_clients, client)  # type: ignore[attr-defined]

        payload = {
            "city": "Delhi",
            "profile": {
                "kids": True,
                "seniors": True,
                "respiratory_condition": True,
                "commute_mode": "two_wheeler",
                "purifier": True,
            },
        }
        first = client.post("/api/advise", json=payload)
        assert first.status_code == 200
        data1 = first.json()
        assert data1["air_quality"]["aqi"] == 245
        assert data1["air_quality"]["aqi_level_label"] == "Very Unhealthy"
        assert data1["air_quality"]["pm2_5"] == 118.2
        assert data1["air_quality"]["pm10"] == 185.4
        assert data1["air_quality"]["source"] == "Open-Meteo Air Quality API"
        assert data1["cache"]["cached"] is False
        assert data1["advisory"]["morning_actions"][0]["why"]
        assert "X-RateLimit-Limit" in first.headers
        assert calls == {"geocode": 1, "aqi": 1}

        second = client.post("/api/advise", json=payload)
        assert second.status_code == 200
        assert second.json()["cache"]["cached"] is True
        assert calls == {"geocode": 1, "aqi": 1}


def test_air_quality_lookup_and_validation_errors(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    valid_gemini_advisory_json: str,
) -> None:
    app, _ = _build_test_app(
        delhi_geocoding_payload, delhi_air_quality_payload, valid_gemini_advisory_json
    )
    with TestClient(app) as client:
        client.portal.call(app._setup_mock_clients, client)  # type: ignore[attr-defined]

        ok_resp = client.get("/api/air-quality", params={"city": "Delhi"})
        assert ok_resp.status_code == 200
        assert ok_resp.json()["air_quality"]["aqi"] == 245

        bad_city = client.post(
            "/api/advise",
            json={"city": "12345", "profile": {"commute_mode": "car"}},
        )
        assert bad_city.status_code == 422

        extra_field = client.post(
            "/api/advise",
            json={"city": "Delhi", "unexpected": True},
        )
        assert extra_field.status_code == 422


def test_missing_gemini_key_returns_offline_fallback_with_friendly_note(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    caplog: Any,
) -> None:
    app, _ = _build_test_app(delhi_geocoding_payload, delhi_air_quality_payload, gemini_json=None)
    with TestClient(app) as client:
        client.portal.call(app._setup_mock_clients, client)  # type: ignore[attr-defined]
        resp = client.post("/api/advise", json={"city": "Delhi"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["advisory_source"] == "offline_fallback"
        assert body["notice"] == "Showing offline guidance because the AI service is unavailable"
        assert body["air_quality"]["aqi"] == 245
        assert body["advisory"]["morning_actions"][0]["why"]
        assert "GEMINI_API_KEY" not in resp.text
        assert "Gemini advisory unavailable" in caplog.text


def test_gemini_upstream_failure_logs_error_and_returns_friendly_fallback(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    caplog: Any,
) -> None:
    app, _ = _build_test_app(
        delhi_geocoding_payload, delhi_air_quality_payload, gemini_json=None
    )

    async def _failing_generate_content(**_: Any) -> Any:
        raise RuntimeError("400 Unknown name additional_properties at generation_config.response_schema")

    with TestClient(app) as client:
        client.portal.call(app._setup_mock_clients, client)  # type: ignore[attr-defined]
        secret_key = "secret-gemini-key-123"
        app.state.gemini_service = GeminiAdvisoryService(
            api_key=secret_key,
            model_name="gemini-3.8-flash",
            client=SimpleNamespace(
                aio=SimpleNamespace(
                    models=SimpleNamespace(generate_content=_failing_generate_content)
                )
            ),
        )
        resp = client.post("/api/advise", json={"city": "Delhi"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["advisory_source"] == "offline_fallback"
        assert body["notice"] == "Showing offline guidance because the AI service is unavailable"
        assert body["air_quality"]["aqi"] == 245
        assert "additional_properties" not in resp.text
        assert "400 Unknown name" not in resp.text
        assert "additional_properties" in caplog.text
        assert "model=gemini-3.8-flash" in caplog.text
        assert "error_class=RuntimeError" in caplog.text
        assert secret_key not in caplog.text


def test_rate_limit_returns_429_with_retry_after(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    valid_gemini_advisory_json: str,
) -> None:
    app, _ = _build_test_app(
        delhi_geocoding_payload,
        delhi_air_quality_payload,
        valid_gemini_advisory_json,
        rate_limit_requests=2,
    )
    with TestClient(app) as client:
        client.portal.call(app._setup_mock_clients, client)  # type: ignore[attr-defined]

        assert client.get("/api/air-quality", params={"city": "Delhi"}).status_code == 200
        assert client.get("/api/air-quality", params={"city": "Delhi"}).status_code == 200
        blocked = client.get("/api/air-quality", params={"city": "Delhi"})
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1


def test_gemini_timeout_returns_fallback_within_limit(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    caplog: Any,
) -> None:
    app, _ = _build_test_app(
        delhi_geocoding_payload, delhi_air_quality_payload, gemini_json=None
    )

    async def _slow_generate_content(**_: Any) -> Any:
        await asyncio.sleep(2.0)
        return SimpleNamespace(text="{}")

    with TestClient(app) as client:
        client.portal.call(app._setup_mock_clients, client)  # type: ignore[attr-defined]
        app.state.gemini_service = GeminiAdvisoryService(
            api_key="test-key",
            model_name="gemini-3.8-flash",
            timeout_seconds=0.05,
            client=SimpleNamespace(
                aio=SimpleNamespace(
                    models=SimpleNamespace(generate_content=_slow_generate_content)
                )
            ),
        )
        started = time.monotonic()
        resp = client.post("/api/advise", json={"city": "Delhi"})
        elapsed = time.monotonic() - started

        assert elapsed < 0.5
        assert resp.status_code == 200
        body = resp.json()
        assert body["advisory_source"] == "offline_fallback"
        assert body["advisory_cached"] is False
        assert body["notice"] == "Showing offline guidance because the AI service is unavailable"
        assert "TimeoutError" in caplog.text


def test_advisory_cache_hit_avoids_second_gemini_call_and_respects_profile(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    valid_gemini_advisory_json: str,
) -> None:
    app, _ = _build_test_app(
        delhi_geocoding_payload, delhi_air_quality_payload, gemini_json=None
    )
    gemini_calls = {"count": 0}

    async def _counting_generate_content(**_: Any) -> Any:
        gemini_calls["count"] += 1
        return SimpleNamespace(text=valid_gemini_advisory_json)

    with TestClient(app) as client:
        client.portal.call(app._setup_mock_clients, client)  # type: ignore[attr-defined]
        app.state.gemini_service = GeminiAdvisoryService(
            api_key="test-key",
            client=SimpleNamespace(
                aio=SimpleNamespace(
                    models=SimpleNamespace(generate_content=_counting_generate_content)
                )
            ),
        )

        payload_a = {
            "city": "Delhi",
            "profile": {
                "kids": True,
                "seniors": False,
                "respiratory_condition": True,
                "commute_mode": "two_wheeler",
                "purifier": True,
            },
        }
        first = client.post("/api/advise", json=payload_a)
        assert first.status_code == 200
        assert first.json()["advisory_cached"] is False
        assert gemini_calls["count"] == 1

        # Repeated request with same city, profile, commute mode, and AQI bucket hits cache
        second = client.post("/api/advise", json=payload_a)
        assert second.status_code == 200
        assert second.json()["advisory_cached"] is True
        assert second.json()["advisory_source"] == "gemini"
        assert gemini_calls["count"] == 1

        # Changing commute_mode misses advisory cache and calls Gemini again
        payload_b = {
            "city": "Delhi",
            "profile": {
                "kids": True,
                "seniors": False,
                "respiratory_condition": True,
                "commute_mode": "public_transit",
                "purifier": True,
            },
        }
        third = client.post("/api/advise", json=payload_b)
        assert third.status_code == 200
        assert third.json()["advisory_cached"] is False
        assert gemini_calls["count"] == 2


def test_fallback_responses_are_not_cached(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    valid_gemini_advisory_json: str,
) -> None:
    app, _ = _build_test_app(
        delhi_geocoding_payload, delhi_air_quality_payload, gemini_json=None
    )
    state = {"fail": True, "calls": 0}

    async def _flaky_generate_content(**_: Any) -> Any:
        state["calls"] += 1
        if state["fail"]:
            exc = RuntimeError("503 UNAVAILABLE")
            exc.code = 503  # type: ignore[attr-defined]
            raise exc
        return SimpleNamespace(text=valid_gemini_advisory_json)

    with TestClient(app) as client:
        client.portal.call(app._setup_mock_clients, client)  # type: ignore[attr-defined]
        app.state.gemini_service = GeminiAdvisoryService(
            api_key="test-key",
            client=SimpleNamespace(
                aio=SimpleNamespace(
                    models=SimpleNamespace(generate_content=_flaky_generate_content)
                )
            ),
        )

        # First call fails -> offline fallback (must NOT be cached)
        first = client.post("/api/advise", json={"city": "Delhi"})
        assert first.status_code == 200
        assert first.json()["advisory_source"] == "offline_fallback"
        assert first.json()["advisory_cached"] is False
        assert state["calls"] == 1

        # Gemini recovers -> second call MUST invoke Gemini rather than serving cached fallback
        state["fail"] = False
        second = client.post("/api/advise", json={"city": "Delhi"})
        assert second.status_code == 200
        assert second.json()["advisory_source"] == "gemini"
        assert second.json()["advisory_cached"] is False
        assert state["calls"] == 2


def test_frontend_js_has_abort_controller_timeout_and_finally_cleanup(
    delhi_geocoding_payload: dict[str, Any],
    delhi_air_quality_payload: dict[str, Any],
    valid_gemini_advisory_json: str,
) -> None:
    app, _ = _build_test_app(
        delhi_geocoding_payload, delhi_air_quality_payload, valid_gemini_advisory_json
    )
    with TestClient(app) as client:
        js = client.get("/static/app.js")
        assert js.status_code == 200
        assert "AbortController" in js.text
        assert "30000" in js.text
        assert "finally" in js.text
        assert "setLoading(false)" in js.text
