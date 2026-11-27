# Urban Air Quality Assistant (India)

FastAPI web application and API that fetches live AQI, PM2.5, and PM10 measurements for Indian cities from the **Open-Meteo Air Quality & Geocoding APIs**, caches AQI responses for **10 minutes**, and calls **Gemini** to produce strict JSON household advisories tailored to vulnerability and commute profiles.

## Key Guarantees

- **Authoritative Measurements Only**: AQI (`us_aqi`), `pm2_5`, and `pm10` come exclusively from Open-Meteo and deterministic US AQI classification in [`app/open_meteo.py`](app/open_meteo.py). The LLM never generates AQI numbers.
- **10-Minute AQI Caching**: Open-Meteo AQI payloads are cached for 600 seconds in [`app/cache.py`](app/cache.py).
- **Strict Pydantic Validation**: Request payloads, Open-Meteo responses, and Gemini JSON outputs are validated in [`app/schemas.py`](app/schemas.py). `GeminiAdvisoryOutput` (passed to Gemini `response_schema`) omits `additionalProperties`, while `StrictGeminiAdvisoryOutput` enforces `extra="forbid"` post-response.
- **Graceful Offline Fallback**: When Gemini is unavailable or unconfigured, errors are logged server-side and [`app/fallback.py`](app/fallback.py) serves a deterministic rule-based plan with `"Showing offline guidance because the AI service is unavailable"`.
- **Per-IP Rate Limiting**: Sliding-window rate limiting in [`app/rate_limit.py`](app/rate_limit.py) emits `X-RateLimit-*` headers and returns `429` with `Retry-After`.
- **Accessible HTML UI**: Served at `/` with ARIA landmarks, `aria-live` announcements, keyboard-navigable ARIA `tablist`/`tabpanel` controls, and explicit text AQI level labels alongside color.

## Local Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set environment variables (see `.env.example`):

```bash
GEMINI_API_KEY=your-api-key
# Optional: override the primary Gemini model (defaults to gemini-3.8-flash)
GEMINI_MODEL=gemini-3.8-flash
# Optional: comma-separated fallback Gemini models tried once on 503/429 (default: empty)
GEMINI_FALLBACK_MODELS=
# Optional: overall backend Gemini timeout in seconds (default: 25, under 30s browser timeout)
GEMINI_TIMEOUT_SECONDS=25
# Optional: per-request Gemini HTTP deadline in ms (default: 12000, minimum enforced: 10000)
GEMINI_HTTP_TIMEOUT_MS=12000
```

Run the server:

```bash
uvicorn app.main:app --reload --port 8080
```

Run tests (mocked network):

```bash
pytest -v
```

## Cloud Run Deployment

Build and deploy using [`Dockerfile`](Dockerfile):

```bash
gcloud run deploy urban-air-quality-assistant \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --set-env-vars GEMINI_MODEL=gemini-3.8-flash \
  --set-secrets GEMINI_API_KEY=GEMINI_API_KEY:latest
```
