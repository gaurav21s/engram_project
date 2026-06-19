"""Async Engram store using ``AsyncEngramClient``.

The sync ``EngramStore.ingest_tickets`` adds tickets one-by-one; for large
corpora that is the slow part. This async variant fires the adds concurrently
with ``asyncio.gather`` (bounded by a semaphore so we stay polite to the API),
which is the realistic way to bulk-load a memory store.

Use it when you need throughput:

    ids = asyncio.run(AsyncEngramStore().ingest_pre_extracted(tickets))
"""
from __future__ import annotations

import asyncio

from engram import AsyncEngramClient, PreExtractedInput, PreExtractedItem

from support_bot import config
from support_bot.data import Ticket
from support_bot.logging_setup import get_logger

log = get_logger(__name__)


class AsyncEngramStore:
    def __init__(self, api_key: str | None = None, concurrency: int = 8) -> None:
        self.client = AsyncEngramClient(api_key=api_key or config.ENGRAM_API_KEY)
        self._sem = asyncio.Semaphore(concurrency)

    async def _add_batch(self, batch: list[Ticket], scope: str, topic: str) -> list[str]:
        async with self._sem:
            run = await self.client.memories.add(
                PreExtractedInput(
                    items=[PreExtractedItem(content=t.as_memory(), topic=topic) for t in batch]
                ),
                user_id=scope,
            )
            st = await self.client.runs.wait(run.run_id, timeout=120.0)
            return [op.memory_id for op in getattr(st, "memories_created", []) or []]

    async def ingest_pre_extracted(
        self,
        tickets: list[Ticket],
        *,
        user_id: str | None = None,
        batch_size: int = 25,
        topic: str = config.DEFAULT_TOPIC,
    ) -> list[str]:
        """Concurrently bulk-load tickets (lossless) and return created ids."""
        scope = user_id or config.KB_SCOPE
        batches = [tickets[i : i + batch_size] for i in range(0, len(tickets), batch_size)]
        log.info("async ingest: %d tickets in %d batches", len(tickets), len(batches))
        results = await asyncio.gather(*(self._add_batch(b, scope, topic) for b in batches))
        created = [mid for batch_ids in results for mid in batch_ids]
        log.info("async ingest done: %d memories stored", len(created))
        return created

    async def recall(self, query: str, *, user_id: str, k: int = config.KB_TOP_K) -> list[str]:
        from engram import HybridRetrieval

        res = await self.client.memories.search(
            query=query, user_id=user_id, retrieval_config=HybridRetrieval(limit=k)
        )
        return [m.content or "" for m in res]

    async def aclose(self) -> None:
        await self.client.aclose()
