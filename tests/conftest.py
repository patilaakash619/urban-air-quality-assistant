"""Shared test fixtures and mock payloads for Urban Air Quality Assistant."""

import json
from typing import Any

import pytest


class FakeClock:
    """Deterministic monotonic clock for testing TTL caching and rate limiting."""

    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def delhi_geocoding_payload() -> dict[str, Any]:
    return {
        "results": [
            {
                "id": 4900001,
                "name": "Delhi",
                "latitude": 42.2781,
                "longitude": -74.9159,
                "country_code": "US",
                "country": "United States",
                "admin1": "New York",
                "timezone": "America/New_York",
                "population": 5000,
            },
            {
                "id": 1273294,
                "name": "Delhi",
                "latitude": 28.65195,
                "longitude": 77.23149,
                "country_code": "IN",
                "country": "India",
                "admin1": "Delhi",
                "timezone": "Asia/Kolkata",
                "population": 10927986,
            },
        ]
    }


@pytest.fixture
def delhi_air_quality_payload() -> dict[str, Any]:
    return {
        "latitude": 28.625,
        "longitude": 77.25,
        "timezone": "Asia/Kolkata",
        "current": {
            "time": "2026-11-27T21:00",
            "us_aqi": 245,
            "european_aqi": 112,
            "pm10": 185.4,
            "pm2_5": 118.2,
        },
    }


@pytest.fixture
def valid_gemini_advisory_dict() -> dict[str, Any]:
    return {
        "verdict": (
            "Air quality is Very Unhealthy for a household with children and respiratory sensitivity; "
            "keep strenuous activity indoors and use N95 protection outside."
        ),
        "morning_actions": [
            {
                "action": "Keep children indoors for morning play and delay outdoor walks until afternoon.",
                "why": "Morning inversion traps fine PM2.5 near street level, increasing pediatric airway inflammation.",
                "impact_type": "health",
            }
        ],
        "afternoon_actions": [
            {
                "action": "Briefly ventilate rooms only if cross-breeze is needed, then close windows before dusk.",
                "why": "Afternoon atmospheric mixing lowers ground-level concentration slightly before evening stagnation.",
                "impact_type": "health",
            }
        ],
        "evening_actions": [
            {
                "action": "Run the HEPA purifier on medium-high in bedrooms and avoid burning incense or dhoop.",
                "why": "Eliminates indoor combustion particles and reduces overnight PM2.5 inhalation.",
                "impact_type": "both",
            }
        ],
        "indoor_tips": [
            {
                "action": "Use damp mopping instead of dry broom sweeping on floors.",
                "why": "Prevents settled coarse PM10 dust from resuspending into indoor breathing zones.",
                "impact_type": "health",
            }
        ],
        "sustainable_alternatives": [
            {
                "action": "Replace short two-wheeler errands with metro rail or shared electric auto-rickshaw.",
                "why": "Cuts tailpipe PM2.5 and NOx emissions while reducing rider exposure in traffic.",
                "impact_type": "emission",
            }
        ],
    }


@pytest.fixture
def valid_gemini_advisory_json(valid_gemini_advisory_dict: dict[str, Any]) -> str:
    return json.dumps(valid_gemini_advisory_dict)
