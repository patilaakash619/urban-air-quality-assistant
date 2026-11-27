"""Open-Meteo Geocoding and Air Quality API client with 10-minute AQI caching."""

import httpx

from app.cache import AsyncTTLCache
from app.schemas import (
    AQICategory,
    AirQualityMeasurement,
    CacheMetadata,
    GeocodingApiResponse,
    GeocodingResult,
    LocationInfo,
    OpenMeteoAirQualityResponse,
)


class CityNotFoundError(Exception):
    """Raised when the requested city cannot be resolved in India."""


class UpstreamServiceError(Exception):
    """Raised when an upstream weather/air-quality API fails or returns invalid data."""


def classify_us_aqi(aqi: int) -> tuple[AQICategory, int, str]:
    """Deterministically map a measured US AQI integer to its category, level, and summary."""
    if aqi <= 50:
        return (
            AQICategory.GOOD,
            1,
            "Air quality is satisfactory with minimal health risk for most residents.",
        )
    if aqi <= 100:
        return (
            AQICategory.MODERATE,
            2,
            "Air quality is acceptable; unusually sensitive individuals may experience mild symptoms.",
        )
    if aqi <= 150:
        return (
            AQICategory.UNHEALTHY_FOR_SENSITIVE_GROUPS,
            3,
            "Children, older adults, and people with respiratory conditions may experience health effects.",
        )
    if aqi <= 200:
        return (
            AQICategory.UNHEALTHY,
            4,
            "Everyone may begin to experience health effects; sensitive groups face higher risk.",
        )
    if aqi <= 300:
        return (
            AQICategory.VERY_UNHEALTHY,
            5,
            "Health alert: risk of serious health effects is elevated for the entire population.",
        )
    return (
        AQICategory.HAZARDOUS,
        6,
        "Health warning of emergency conditions; everyone is likely to be affected.",
    )


def _select_indian_city(results: list[GeocodingResult], query: str) -> GeocodingResult:
    """Pick the best Indian city match from Open-Meteo geocoding results."""
    indian_results = [r for r in results if r.country_code.upper() == "IN"]
    if not indian_results:
        raise CityNotFoundError(f"No Indian city found matching '{query}'.")

    normalized = query.strip().casefold()
    exact_matches = [r for r in indian_results if r.name.strip().casefold() == normalized]
    candidates = exact_matches or indian_results
    candidates.sort(key=lambda r: r.population or 0, reverse=True)
    return candidates[0]


class OpenMeteoClient:
    """Client for Open-Meteo Geocoding and Air Quality APIs with TTL caching."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        geocoding_url: str,
        air_quality_url: str,
        aqi_cache: AsyncTTLCache[AirQualityMeasurement],
        geocoding_cache: AsyncTTLCache[LocationInfo],
    ) -> None:
        self._http = http_client
        self._geocoding_url = geocoding_url
        self._air_quality_url = air_quality_url
        self._aqi_cache = aqi_cache
        self._geocoding_cache = geocoding_cache

    async def geocode_indian_city(self, city: str) -> LocationInfo:
        """Resolve an Indian city name to latitude and longitude using Open-Meteo Geocoding."""
        cache_key = city.strip().casefold()
        cached = await self._geocoding_cache.get(cache_key)
        if cached is not None:
            return cached[0]

        try:
            response = await self._http.get(
                self._geocoding_url,
                params={
                    "name": city.strip(),
                    "count": 10,
                    "language": "en",
                    "format": "json",
                    "countryCode": "IN",
                },
            )
            response.raise_for_status()
            payload = GeocodingApiResponse.model_validate(response.json())
        except httpx.HTTPStatusError as exc:
            raise UpstreamServiceError(
                f"Open-Meteo Geocoding returned HTTP {exc.response.status_code}."
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise UpstreamServiceError("Failed to contact Open-Meteo Geocoding API.") from exc

        match = _select_indian_city(payload.results, city)
        location = LocationInfo(
            city=match.name,
            state=match.admin1,
            country=match.country or "India",
            country_code=match.country_code.upper() or "IN",
            latitude=match.latitude,
            longitude=match.longitude,
            timezone=match.timezone or "Asia/Kolkata",
        )
        await self._geocoding_cache.set(cache_key, location)
        return location

    async def get_air_quality(
        self, location: LocationInfo
    ) -> tuple[AirQualityMeasurement, CacheMetadata]:
        """Fetch live AQI, PM2.5, and PM10 from Open-Meteo, cached for 10 minutes."""
        cache_key = f"{location.latitude:.4f},{location.longitude:.4f}"
        cached = await self._aqi_cache.get(cache_key)
        if cached is not None:
            measurement, remaining = cached
            return measurement, CacheMetadata(
                cached=True,
                ttl_seconds=self._aqi_cache.ttl_seconds,
                expires_in_seconds=remaining,
            )

        try:
            response = await self._http.get(
                self._air_quality_url,
                params={
                    "latitude": location.latitude,
                    "longitude": location.longitude,
                    "current": "us_aqi,european_aqi,pm10,pm2_5",
                    "timezone": "Asia/Kolkata",
                },
            )
            response.raise_for_status()
            payload = OpenMeteoAirQualityResponse.model_validate(response.json())
        except httpx.HTTPStatusError as exc:
            raise UpstreamServiceError(
                f"Open-Meteo Air Quality returned HTTP {exc.response.status_code}."
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise UpstreamServiceError("Failed to contact Open-Meteo Air Quality API.") from exc

        current = payload.current
        if current.us_aqi is None or current.pm2_5 is None or current.pm10 is None:
            raise UpstreamServiceError(
                "Open-Meteo Air Quality API returned incomplete pollutant measurements."
            )

        aqi_int = int(round(current.us_aqi))
        eu_aqi_int = int(round(current.european_aqi)) if current.european_aqi is not None else None
        level_label, level_number, level_summary = classify_us_aqi(aqi_int)

        measurement = AirQualityMeasurement(
            aqi=aqi_int,
            aqi_level_label=level_label,
            aqi_level_number=level_number,
            aqi_level_summary=level_summary,
            european_aqi=eu_aqi_int,
            pm2_5=round(current.pm2_5, 1),
            pm10=round(current.pm10, 1),
            measured_at=current.time,
        )
        ttl = await self._aqi_cache.set(cache_key, measurement)
        return measurement, CacheMetadata(
            cached=False,
            ttl_seconds=ttl,
            expires_in_seconds=ttl,
        )

    async def lookup_city_air_quality(
        self, city: str
    ) -> tuple[LocationInfo, AirQualityMeasurement, CacheMetadata]:
        """Resolve an Indian city and fetch its cached or live air quality measurement."""
        location = await self.geocode_indian_city(city)
        measurement, cache_meta = await self.get_air_quality(location)
        return location, measurement, cache_meta
