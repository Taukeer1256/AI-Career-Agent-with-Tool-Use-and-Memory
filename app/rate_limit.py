"""In-memory sliding-window rate limiter and FastAPI dependency."""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, Response, status

from app.config import Settings, get_settings


@dataclass(slots=True)
class RateLimitDecision:
    """Outcome of checking a rate-limit bucket."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


class SlidingWindowRateLimiter:
    """Async-safe sliding-window rate limiter keyed by user or client IP."""

    def __init__(
        self,
        *,
        requests_per_minute: int,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._limit = max(1, requests_per_minute)
        self._window = window_seconds
        self._clock = clock or time.monotonic
        self._buckets: dict[str, deque[float]] = {}
        self._lock = asyncio.Lock()

    @property
    def limit(self) -> int:
        """Return configured maximum requests per window."""
        return self._limit

    async def check(self, key: str) -> RateLimitDecision:
        """Record a request if within limit, otherwise return retry_after_seconds."""
        now = self._clock()
        cutoff = now - self._window

        async with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._limit:
                oldest = bucket[0]
                retry_after = max(1, math.ceil((oldest + self._window) - now))
                return RateLimitDecision(
                    allowed=False,
                    limit=self._limit,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            bucket.append(now)
            remaining = max(0, self._limit - len(bucket))
            return RateLimitDecision(
                allowed=True,
                limit=self._limit,
                remaining=remaining,
                retry_after_seconds=0,
            )


def get_rate_limiter(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> SlidingWindowRateLimiter:
    """Return the app-scoped SlidingWindowRateLimiter, creating it lazily if needed."""
    limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        limiter = SlidingWindowRateLimiter(
            requests_per_minute=settings.rate_limit_requests_per_minute
        )
        request.app.state.rate_limiter = limiter
    return limiter


async def check_rate_limit(
    request: Request,
    response: Response,
    limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> RateLimitDecision:
    """Enforce per-user/IP rate limits and attach X-RateLimit headers."""
    user_id = (request.headers.get("X-User-Id") or "").strip()
    if user_id:
        bucket_key = f"user:{user_id}"
    else:
        host = request.client.host if request.client else "unknown"
        bucket_key = f"ip:{host}"

    decision = await limiter.check(bucket_key)
    headers = {
        "X-RateLimit-Limit": str(decision.limit),
        "X-RateLimit-Remaining": str(decision.remaining),
    }

    if not decision.allowed:
        headers["Retry-After"] = str(decision.retry_after_seconds)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers=headers,
        )

    for header_name, header_val in headers.items():
        response.headers[header_name] = header_val
    return decision
