from __future__ import annotations

import asyncio
import os
from typing import List, Optional

import redis.asyncio as redis
import asyncpg


class ConversationMemory:
    def __init__(self, backend: str = "redis", redis_url: Optional[str] = None, postgres_url: Optional[str] = None, max_messages: int = 100):
        self.backend = backend
        self.max_messages = max_messages
        self._redis: Optional[redis.Redis] = None
        self._pg_pool: Optional[asyncpg.Pool] = None
        if backend == "redis" and redis_url:
            self._redis = redis.from_url(redis_url)
        if backend == "postgres" and postgres_url:
            self._postgres_url = postgres_url
        else:
            self._postgres_url = None

    async def init_postgres(self):
        if self.backend != "postgres" or not self._postgres_url:
            return
        self._pg_pool = await asyncpg.create_pool(self._postgres_url, min_size=1, max_size=5)
        async with self._pg_pool.acquire() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    user_id TEXT,
                    role TEXT,
                    content TEXT,
                    ts TIMESTAMP DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_user_ts ON messages(user_id, ts);
                """
            )

    async def add(self, user_id: int, role: str, content: str) -> None:
        if self.backend == "redis" and self._redis:
            key = f"telai:history:{user_id}"
            await self._redis.rpush(key, f"{role}:{content}")
            await self._redis.ltrim(key, -self.max_messages, -1)
        elif self.backend == "postgres" and self._pg_pool:
            async with self._pg_pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO messages(user_id, role, content) VALUES ($1, $2, $3)",
                    str(user_id), role, content,
                )
                await conn.execute(
                    """
                    DELETE FROM messages
                    WHERE user_id=$1 AND ts < (
                        SELECT ts FROM messages WHERE user_id=$1 ORDER BY ts DESC OFFSET $2 LIMIT 1
                    )
                    """,
                    str(user_id), self.max_messages - 1,
                )

    async def summarize_if_needed(self, user_id: int, threshold: int, task_store: Optional["TaskStore"], llm_summarizer) -> None:
        recent = await self.get_recent(user_id, threshold + 2)
        if len(recent) < threshold:
            return
        content = "\n".join(recent[-threshold:])
        summary = await llm_summarizer(content)
        if task_store and summary:
            await task_store.set_summary(user_id, summary)

    async def get_recent(self, user_id: int, k: int) -> List[str]:
        if self.backend == "redis" and self._redis:
            key = f"telai:history:{user_id}"
            items = await self._redis.lrange(key, -k, -1)
            return [i.decode("utf-8") for i in items]
        elif self.backend == "postgres" and self._pg_pool:
            async with self._pg_pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT role, content FROM messages WHERE user_id=$1 ORDER BY ts DESC LIMIT $2",
                    str(user_id), k,
                )
            rows = list(rows)[::-1]
            return [f"{r['role']}:{r['content']}" for r in rows]
        return []


class TaskStore:
    """Хранилище задач: per-user summary (postgres/redis)."""

    def __init__(self, backend: str = "postgres", redis_url: Optional[str] = None, postgres_url: Optional[str] = None):
        self.backend = backend
        self._redis: Optional[redis.Redis] = redis.from_url(redis_url) if (backend == "redis" and redis_url) else None
        self._pg_pool: Optional[asyncpg.Pool] = None
        self._postgres_url = postgres_url

    async def init_postgres(self):
        if self.backend != "postgres" or not self._postgres_url:
            return
        self._pg_pool = await asyncpg.create_pool(self._postgres_url, min_size=1, max_size=5)
        async with self._pg_pool.acquire() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_summary (
                    user_id TEXT PRIMARY KEY,
                    summary TEXT,
                    ts TIMESTAMP DEFAULT NOW()
                );
                """
            )

    async def set_summary(self, user_id: int, summary: str) -> None:
        if self.backend == "redis" and self._redis:
            key = f"telai:task:summary:{user_id}"
            await self._redis.set(key, summary)
            return
        if self.backend == "postgres" and self._pg_pool:
            async with self._pg_pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO task_summary(user_id, summary) VALUES ($1, $2) ON CONFLICT (user_id) DO UPDATE SET summary=EXCLUDED.summary, ts=NOW()",
                    str(user_id), summary,
                )

    async def get_summary(self, user_id: int) -> Optional[str]:
        if self.backend == "redis" and self._redis:
            key = f"telai:task:summary:{user_id}"
            val = await self._redis.get(key)
            return val.decode("utf-8") if val else None
        if self.backend == "postgres" and self._pg_pool:
            async with self._pg_pool.acquire() as conn:
                row = await conn.fetchrow("SELECT summary FROM task_summary WHERE user_id=$1", str(user_id))
                return row["summary"] if row else None
        return None


    def _sqlite_get_recent(self, user_id: int, k: int) -> List[str]:
        conn = sqlite3.connect(self._sqlite_path)
        cur = conn.cursor()
        cur.execute(
            "SELECT role, content FROM messages WHERE user_id=? ORDER BY ts DESC LIMIT ?",
            (str(user_id), k),
        )
        rows = cur.fetchall()
        conn.close()
        rows.reverse()
        return [f"{r}:{c}" for r, c in rows]


