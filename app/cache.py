"""Async-safe TTL cache with pluggable monotonic clock for deterministic tests."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import time
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class CacheEntry(Generic[T]):
    """Stored value paired with its expiration timestamp."""

    value: T
    expires_at: float


class AsyncTTLCache(Generic[T]):
    """In-memory TTL cache safe for concurrent asyncio access."""

    def __init__(
        self,
        ttl_seconds: int = 600,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl_seconds = ttl_seconds
        self._clock = clock or time.monotonic
        self._entries: dict[str, CacheEntry[T]] = {}
        self._lock = asyncio.Lock()

    @property
    def ttl_seconds(self) -> int:
        return self._ttl_seconds

    async def get(self, key: str) -> tuple[T, int] | None:
        """Return `(value, remaining_seconds)` if present and unexpired, else `None`."""
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            now = self._clock()
            remaining = entry.expires_at - now
            if remaining <= 0:
                del self._entries[key]
                return None
            return entry.value, max(0, int(remaining))

    async def set(self, key: str, value: T) -> int:
        """Store `value` under `key` for `ttl_seconds` and return TTL."""
        async with self._lock:
            now = self._clock()
            self._entries[key] = CacheEntry(
                value=value,
                expires_at=now + self._ttl_seconds,
            )
            self._evict_expired_locked(now)
            return self._ttl_seconds

    async def clear(self) -> None:
        """Remove all entries from the cache."""
        async with self._lock:
            self._entries.clear()

    def _evict_expired_locked(self, now: float) -> None:
        expired_keys = [k for k, v in self._entries.items() if v.expires_at <= now]
        for key in expired_keys:
            del self._entries[key]
