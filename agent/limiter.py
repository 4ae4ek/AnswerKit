from __future__ import annotations

import time
from typing import Optional

import redis.asyncio as redis


class RateLimiter:
    def __init__(self, requests_per_minute: int, redis_url: Optional[str] = None, redis_client: Optional[redis.Redis] = None):
        self.requests_per_minute = requests_per_minute
        self._redis = redis_client or (redis.from_url(redis_url) if redis_url else None)

    async def allow(self, user_id: int) -> bool:
        window = 60
        now = int(time.time())
        bucket = now // window
        key = f"telai:rate:{user_id}:{bucket}"
        if self._redis:
            count = await self._redis.incr(key)
            if count == 1:
                await self._redis.expire(key, window)
            return count <= self.requests_per_minute
        # Fallback in-memory (stateless across workers): always allow
        return True


