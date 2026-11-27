"""Unit tests for Open-Meteo Geocoding, AQI measurement, and 10-minute TTL caching."""

import httpx
import pytest

from app.cache import AsyncTTLCache
from app.open_meteo import (
    CityNotFoundError,
    OpenMeteoClient,
    UpstreamServiceError,
    classify_us_aqi,
)
from app.schemas import AQICategory, AirQualityMeasurement, LocationInfo
from tests.conftest import FakeClock


@pytest.mark.parametrize(
    ("aqi", "expected_label", "expected_level"),
    [
        (25, AQICategory.GOOD, 1),
        (75, AQICategory.MODERATE, 2),
        (125, AQICategory.UNHEALTHY_FOR_SENSITIVE_GROUPS, 3),
        (175, AQICategory.UNHEALTHY, 4),
        (245, AQICategory.VERY_UNHEALTHY, 5),
        (350, AQICategory.HAZARDOUS, 6),
    ],
)
def test_classify_us_aqi_deterministic(
    aqi: int, expected_label: AQICategory, expected_level: int
) -> None:
    label, level, summary = classify_us_aqi(aqi)
    assert label == expected_label
    assert level == expected_level
    assert len(summary) > 10


async def test_open_meteo_geocoding_and_10_minute_cache(
    delhi_geocoding_payload: dict,
    delhi_air_quality_payload: dict,
) -> None:
    clock = FakeClock(initial=1000.0)
    calls = {"geocode": 0, "aqi": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            calls["geocode"] += 1
            return httpx.Response(200, json=delhi_geocoding_payload)
        if "air-quality-api.open-meteo.com" in str(request.url):
            calls["aqi"] += 1
            return httpx.Response(200, json=delhi_air_quality_payload)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenMeteoClient(
            http_client=http_client,
            geocoding_url="https://geocoding-api.open-meteo.com/v1/search",
            air_quality_url="https://air-quality-api.open-meteo.com/v1/air-quality",
            aqi_cache=AsyncTTLCache[AirQualityMeasurement](ttl_seconds=600, clock=clock),
            geocoding_cache=AsyncTTLCache[LocationInfo](ttl_seconds=86400, clock=clock),
        )

        # First call -> live fetch
        loc1, aq1, cache1 = await client.lookup_city_air_quality("Delhi")
        assert loc1.country_code == "IN"
        assert loc1.latitude == pytest.approx(28.65195)
        assert aq1.aqi == 245
        assert aq1.aqi_level_label == AQICategory.VERY_UNHEALTHY
        assert aq1.pm2_5 == 118.2
        assert aq1.pm10 == 185.4
        assert cache1.cached is False
        assert cache1.ttl_seconds == 600
        assert calls == {"geocode": 1, "aqi": 1}

        # Second call after 5 minutes (300s) -> hits 10-minute AQI cache
        clock.advance(300.0)
        _, aq2, cache2 = await client.lookup_city_air_quality("delhi")
        assert aq2.aqi == 245
        assert cache2.cached is True
        assert cache2.expires_in_seconds == 300
        assert calls == {"geocode": 1, "aqi": 1}

        # Third call after another 301s (total 601s > 600s) -> AQI cache expired, refetches AQI
        clock.advance(301.0)
        _, aq3, cache3 = await client.lookup_city_air_quality("Delhi")
        assert aq3.aqi == 245
        assert cache3.cached is False
        assert calls == {"geocode": 1, "aqi": 2}


async def test_open_meteo_rejects_non_indian_city() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "name": "London",
                        "latitude": 51.5085,
                        "longitude": -0.1257,
                        "country_code": "GB",
                        "country": "United Kingdom",
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenMeteoClient(
            http_client=http_client,
            geocoding_url="https://geocoding-api.open-meteo.com/v1/search",
            air_quality_url="https://air-quality-api.open-meteo.com/v1/air-quality",
            aqi_cache=AsyncTTLCache[AirQualityMeasurement](ttl_seconds=600),
            geocoding_cache=AsyncTTLCache[LocationInfo](ttl_seconds=86400),
        )
        with pytest.raises(CityNotFoundError):
            await client.lookup_city_air_quality("London")


async def test_open_meteo_incomplete_aqi_raises_upstream_error(
    delhi_geocoding_payload: dict,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(200, json=delhi_geocoding_payload)
        return httpx.Response(
            200,
            json={
                "latitude": 28.6,
                "longitude": 77.2,
                "timezone": "Asia/Kolkata",
                "current": {"time": "2026-11-27T21:00", "us_aqi": None, "pm2_5": None, "pm10": 10.0},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenMeteoClient(
            http_client=http_client,
            geocoding_url="https://geocoding-api.open-meteo.com/v1/search",
            air_quality_url="https://air-quality-api.open-meteo.com/v1/air-quality",
            aqi_cache=AsyncTTLCache[AirQualityMeasurement](ttl_seconds=600),
            geocoding_cache=AsyncTTLCache[LocationInfo](ttl_seconds=86400),
        )
        with pytest.raises(UpstreamServiceError):
            await client.lookup_city_air_quality("Delhi")
