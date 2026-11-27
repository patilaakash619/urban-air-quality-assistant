"""Unit tests for the sliding-window rate limiter."""

from app.rate_limit import SlidingWindowRateLimiter
from tests.conftest import FakeClock


async def test_rate_limiter_enforces_quota_and_recovers_after_window() -> None:
    clock = FakeClock(initial=500.0)
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60, clock=clock)

    first = await limiter.check("10.0.0.1")
    assert first.allowed is True
    assert first.remaining == 1

    second = await limiter.check("10.0.0.1")
    assert second.allowed is True
    assert second.remaining == 0

    blocked = await limiter.check("10.0.0.1")
    assert blocked.allowed is False
    assert blocked.retry_after_seconds == 60

    # Different IP has its own quota
    other_ip = await limiter.check("10.0.0.2")
    assert other_ip.allowed is True

    # Advancing past the 60s window restores quota
    clock.advance(60.1)
    recovered = await limiter.check("10.0.0.1")
    assert recovered.allowed is True
    assert recovered.remaining == 1
