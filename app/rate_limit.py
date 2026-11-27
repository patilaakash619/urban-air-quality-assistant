"""In-memory sliding-window per-IP rate limiter for FastAPI routes."""

import asyncio
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
import math
import time

from fastapi import HTTPException, Request, Response, status


@dataclass(slots=True, frozen=True)
class RateLimitDecision:
    """Outcome of a single rate limit evaluation."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


class SlidingWindowRateLimiter:
    """Async sliding-window rate limiter keyed by client identifier."""

    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: int = 60,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    @property
    def max_requests(self) -> int:
        return self._max_requests

    @property
    def window_seconds(self) -> int:
        return self._window_seconds

    async def check(self, client_key: str) -> RateLimitDecision:
        """Record a request if within quota and return the rate-limit decision."""
        async with self._lock:
            now = self._clock()
            cutoff = now - self._window_seconds
            bucket = self._hits[client_key]

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                retry_after = max(1, math.ceil((bucket[0] + self._window_seconds) - now))
                return RateLimitDecision(
                    allowed=False,
                    limit=self._max_requests,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            bucket.append(now)
            remaining = max(0, self._max_requests - len(bucket))
            return RateLimitDecision(
                allowed=True,
                limit=self._max_requests,
                remaining=remaining,
                retry_after_seconds=0,
            )

    async def reset(self) -> None:
        """Clear all recorded request timestamps."""
        async with self._lock:
            self._hits.clear()


def extract_client_ip(request: Request, trust_proxy_headers: bool = True) -> str:
    """Resolve client IP from X-Forwarded-For (Cloud Run) or socket peer."""
    if trust_proxy_headers:
        forwarded_for = request.headers.get("x-forwarded-for")
        if forwarded_for:
            first_ip = forwarded_for.split(",")[0].strip()
            if first_ip:
                return first_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


async def enforce_rate_limit(
    request: Request,
    response: Response,
    limiter: SlidingWindowRateLimiter,
    trust_proxy_headers: bool = True,
) -> None:
    """FastAPI helper that sets rate-limit headers and raises HTTP 429 when exceeded."""
    client_ip = extract_client_ip(request, trust_proxy_headers=trust_proxy_headers)
    decision = await limiter.check(client_ip)

    response.headers["X-RateLimit-Limit"] = str(decision.limit)
    response.headers["X-RateLimit-Remaining"] = str(decision.remaining)

    if not decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Rate limit exceeded ({decision.limit} requests per "
                f"{limiter.window_seconds}s). Please retry in {decision.retry_after_seconds} seconds."
            ),
            headers={
                "Retry-After": str(decision.retry_after_seconds),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
            },
        )
