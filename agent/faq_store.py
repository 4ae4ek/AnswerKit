from __future__ import annotations

import asyncio
import os
from typing import Dict, Optional, List, Tuple

import asyncpg
import redis.asyncio as redis


class FAQStore:
    def __init__(self, backend: str = "postgres", redis_url: Optional[str] = None, postgres_url: Optional[str] = None):
        self.backend = backend
        self._redis = redis.from_url(redis_url) if (backend == "redis" and redis_url) else None
        self._postgres_url = postgres_url
        self._pg_pool: Optional[asyncpg.Pool] = None
        

    async def init_postgres(self):
        if self.backend != "postgres" or not self._postgres_url:
            return
        self._pg_pool = await asyncpg.create_pool(self._postgres_url, min_size=1, max_size=5)
        async with self._pg_pool.acquire() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS faq (
                    id SERIAL PRIMARY KEY,
                    category TEXT,
                    question TEXT,
                    answer TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_faq_cat ON faq(category);
                CREATE UNIQUE INDEX IF NOT EXISTS uq_faq_cat_q ON faq(category, question);
                CREATE TABLE IF NOT EXISTS faq_history (
                    id SERIAL PRIMARY KEY,
                    category TEXT,
                    question TEXT,
                    prev_answer TEXT,
                    actor_id TEXT,
                    ts TIMESTAMP DEFAULT NOW()
                );
                """
            )

    async def add(self, category: str, question: str, answer: str) -> None:
        if self.backend == "redis" and self._redis:
            key = f"telai:faq:{category}:{question}"
            await self._redis.set(key, answer)
            return
        if self.backend == "postgres" and self._pg_pool:
            async with self._pg_pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO faq(category, question, answer) VALUES ($1, $2, $3)",
                    category, question, answer,
                )

    async def find_answer(self, text: str) -> Optional[str]:
        tl = (text or "").lower()
        if self.backend == "redis" and self._redis:
            # Redis неэффективно искать по префиксу; предполагаем ключ точного соответствия
            return None
        if self.backend == "postgres" and self._pg_pool:
            async with self._pg_pool.acquire() as conn:
                rows = await conn.fetch("SELECT question, answer FROM faq")
            for r in rows:
                q = r["question"].lower()
                if any(w in tl for w in q.split()):
                    return r["answer"]
            return None
        return None

    async def bulk_insert(self, rows: List[Tuple[str, str, str]]) -> int:
        if self.backend == "redis" and self._redis:
            pipe = self._redis.pipeline()
            for category, question, answer in rows:
                pipe.set(f"telai:faq:{category}:{question}", answer)
            await pipe.execute()
            return len(rows)
        if self.backend == "postgres" and self._pg_pool:
            async with self._pg_pool.acquire() as conn:
                await conn.executemany("INSERT INTO faq(category, question, answer) VALUES ($1, $2, $3)", rows)
            return len(rows)
        return 0

    async def get(self, category: str, question: str) -> Optional[Tuple[Optional[int], Optional[str]]]:
        if self.backend == "postgres" and self._pg_pool:
            async with self._pg_pool.acquire() as conn:
                row = await conn.fetchrow("SELECT id, answer FROM faq WHERE category=$1 AND question=$2", category, question)
                return (row["id"], row["answer"]) if row else None
        if self.backend == "redis" and self._redis:
            key = f"telai:faq:{category}:{question}"
            val = await self._redis.get(key)
            return (None, val.decode("utf-8")) if val else None
        return None

    async def add_or_update(self, category: str, question: str, answer: str, actor_id: Optional[str] = None) -> str:
        existing = await self.get(category, question)
        if existing and existing[1] is not None:
            prev_answer = existing[1]
            if prev_answer == answer:
                return "unchanged"
            if self.backend == "postgres" and self._pg_pool:
                async with self._pg_pool.acquire() as conn:
                    await conn.execute("UPDATE faq SET answer=$1 WHERE category=$2 AND question=$3", answer, category, question)
                    await conn.execute("INSERT INTO faq_history(category, question, prev_answer, actor_id) VALUES ($1, $2, $3, $4)", category, question, prev_answer, str(actor_id) if actor_id else None)
                return "updated"
            if self.backend == "redis" and self._redis:
                await self._redis.set(f"telai:faq:{category}:{question}", answer)
                return "updated"
        else:
            await self.add(category, question, answer)
            return "inserted"

    async def bulk_upsert(self, rows: List[Tuple[str, str, str]]) -> Tuple[int, int, int]:
        inserted = updated = skipped = 0
        for category, question, answer in rows:
            res = await self.add_or_update(category, question, answer)
            if res == "inserted":
                inserted += 1
            elif res == "updated":
                updated += 1
            else:
                skipped += 1
        return inserted, updated, skipped

    def _sqlite_bulk_insert(self, rows: List[Tuple[str, str, str]]) -> int:
        conn = sqlite3.connect(self._sqlite_path)
        cur = conn.cursor()
        cur.executemany("INSERT INTO faq(category, question, answer) VALUES (?, ?, ?)", rows)
        conn.commit()
        conn.close()
        return len(rows)


