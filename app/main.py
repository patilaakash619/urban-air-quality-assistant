"""FastAPI application entrypoint for the Urban Air Quality Assistant."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import httpx

from app.cache import AsyncTTLCache
from app.config import Settings, get_settings
from app.fallback import OFFLINE_NOTICE, build_fallback_advisory
from app.gemini_client import (
    GeminiAdvisoryService,
    GeminiConfigurationError,
    GeminiUpstreamError,
)
from app.open_meteo import CityNotFoundError, OpenMeteoClient, UpstreamServiceError
from app.rate_limit import SlidingWindowRateLimiter, enforce_rate_limit
from app.schemas import (
    AdvisoryRequest,
    AdvisoryResponse,
    AirQualityLookupResponse,
    AirQualityMeasurement,
    GeminiAdvisoryOutput,
    HouseholdProfile,
    LocationInfo,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)


def build_advisory_cache_key(
    location: LocationInfo,
    measurement: AirQualityMeasurement,
    profile: HouseholdProfile,
) -> str:
    """Build cache key from city, household profile flags, commute mode, and AQI bucket."""
    return (
        f"city={location.city.strip().casefold()}"
        f"|kids={int(profile.kids)}"
        f"|seniors={int(profile.seniors)}"
        f"|resp={int(profile.respiratory_condition)}"
        f"|purifier={int(profile.purifier)}"
        f"|commute={profile.commute_mode.value}"
        f"|aqi_bucket={measurement.aqi_level_number}"
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(resolved_settings.http_timeout_seconds),
            headers={"User-Agent": f"{resolved_settings.app_name}/{resolved_settings.app_version}"},
        )
        aqi_cache = AsyncTTLCache[AirQualityMeasurement](
            ttl_seconds=resolved_settings.aqi_cache_ttl_seconds
        )
        geocoding_cache = AsyncTTLCache[LocationInfo](
            ttl_seconds=resolved_settings.geocoding_cache_ttl_seconds
        )
        advisory_cache = AsyncTTLCache[GeminiAdvisoryOutput](
            ttl_seconds=resolved_settings.advisory_cache_ttl_seconds
        )
        app.state.settings = resolved_settings
        app.state.http_client = http_client
        app.state.advisory_cache = advisory_cache
        app.state.open_meteo_client = OpenMeteoClient(
            http_client=http_client,
            geocoding_url=resolved_settings.open_meteo_geocoding_url,
            air_quality_url=resolved_settings.open_meteo_air_quality_url,
            aqi_cache=aqi_cache,
            geocoding_cache=geocoding_cache,
        )
        app.state.gemini_service = GeminiAdvisoryService(
            api_key=resolved_settings.gemini_api_key,
            model_name=resolved_settings.gemini_model,
            fallback_models=resolved_settings.fallback_model_list,
            timeout_seconds=resolved_settings.gemini_timeout_seconds,
            http_timeout_ms=resolved_settings.gemini_http_timeout_ms,
            max_attempts=resolved_settings.gemini_max_attempts,
        )
        app.state.rate_limiter = SlidingWindowRateLimiter(
            max_requests=resolved_settings.rate_limit_requests,
            window_seconds=resolved_settings.rate_limit_window_seconds,
        )
        try:
            yield
        finally:
            await http_client.aclose()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Live air quality lookups (Open-Meteo) and household-tailored Gemini advisories "
            "for Indian cities."
        ),
        lifespan=lifespan,
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def get_open_meteo(request: Request) -> OpenMeteoClient:
        return request.app.state.open_meteo_client

    def get_gemini(request: Request) -> GeminiAdvisoryService:
        return request.app.state.gemini_service

    def get_advisory_cache(request: Request) -> AsyncTTLCache[GeminiAdvisoryOutput]:
        return request.app.state.advisory_cache

    async def check_rate_limit(request: Request, response: Response) -> None:
        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        app_settings: Settings = request.app.state.settings
        await enforce_rate_limit(
            request=request,
            response=response,
            limiter=limiter,
            trust_proxy_headers=app_settings.trust_proxy_headers,
        )

    @app.get("/", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        """Serve the accessible web interface."""
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    async def health_check(request: Request) -> dict[str, object]:
        """Health check endpoint for Cloud Run readiness/liveness probes."""
        app_settings: Settings = request.app.state.settings
        return {
            "status": "ok",
            "service": app_settings.app_name,
            "version": app_settings.app_version,
            "aqi_cache_ttl_seconds": app_settings.aqi_cache_ttl_seconds,
            "gemini_configured": bool(app_settings.gemini_api_key),
        }

    @app.get(
        "/api/air-quality",
        response_model=AirQualityLookupResponse,
        dependencies=[Depends(check_rate_limit)],
    )
    async def get_air_quality(
        city: str = Query(..., min_length=2, max_length=100, description="Indian city name"),
        open_meteo: OpenMeteoClient = Depends(get_open_meteo),
    ) -> AirQualityLookupResponse:
        """Fetch live or 10-minute cached AQI/PM2.5/PM10 from Open-Meteo for an Indian city."""
        validated = AdvisoryRequest(city=city)
        try:
            location, measurement, cache_meta = await open_meteo.lookup_city_air_quality(
                validated.city
            )
        except CityNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except UpstreamServiceError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

        return AirQualityLookupResponse(
            location=location,
            air_quality=measurement,
            cache=cache_meta,
        )

    @app.post(
        "/api/advise",
        response_model=AdvisoryResponse,
        dependencies=[Depends(check_rate_limit)],
    )
    async def create_advisory(
        payload: AdvisoryRequest,
        open_meteo: OpenMeteoClient = Depends(get_open_meteo),
        gemini: GeminiAdvisoryService = Depends(get_gemini),
        advisory_cache: AsyncTTLCache[GeminiAdvisoryOutput] = Depends(get_advisory_cache),
    ) -> AdvisoryResponse:
        """Return measured Open-Meteo AQI data and a Gemini-generated household advisory."""
        try:
            location, measurement, cache_meta = await open_meteo.lookup_city_air_quality(
                payload.city
            )
        except CityNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except UpstreamServiceError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

        advisory_cache_key = build_advisory_cache_key(location, measurement, payload.profile)
        cached_advisory = await advisory_cache.get(advisory_cache_key)
        if cached_advisory is not None:
            advisory, _ = cached_advisory
            return AdvisoryResponse(
                location=location,
                air_quality=measurement,
                household_profile=payload.profile,
                advisory=advisory,
                advisory_source="gemini",
                advisory_cached=True,
                notice=None,
                cache=cache_meta,
            )

        advisory_source = "gemini"
        notice: str | None = None
        try:
            advisory = await gemini.generate_advisory(
                location=location,
                air_quality=measurement,
                profile=payload.profile,
            )
            await advisory_cache.set(advisory_cache_key, advisory)
        except (GeminiConfigurationError, GeminiUpstreamError, Exception) as exc:
            root_exc = exc.__cause__ if exc.__cause__ is not None else exc
            logger.warning(
                "Gemini advisory unavailable (city=%s, model=%s, error_class=%s); serving rule-based fallback",
                location.city,
                getattr(gemini, "model_name", "unknown"),
                type(root_exc).__name__,
            )
            advisory = build_fallback_advisory(
                location=location,
                air_quality=measurement,
                profile=payload.profile,
            )
            advisory_source = "offline_fallback"
            notice = OFFLINE_NOTICE

        return AdvisoryResponse(
            location=location,
            air_quality=measurement,
            household_profile=payload.profile,
            advisory=advisory,
            advisory_source=advisory_source,
            advisory_cached=False,
            notice=notice,
            cache=cache_meta,
        )

    return app


app = create_app()
