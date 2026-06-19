"""Thin wrapper around the Engram (Weaviate) memory layer.

Two scopes:
* KB_SCOPE    - shared knowledge base of historical tickets (semantic recall).
* customer_id - per-customer memory (the bot remembers an individual).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from engram import (
    EngramClient,
    FetchRetrieval,
    HybridRetrieval,
    PreExtractedInput,
    PreExtractedItem,
)
from engram.errors import APIError

from support_bot import config
from support_bot.data import Ticket
from support_bot.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class Recalled:
    content: str
    score: float
    char_len: int
    memory_id: str = ""   # Engram memory id -> usable with get_memory / delete_memory
    topic: str = ""


class EngramStore:
    def __init__(self, api_key: str | None = None) -> None:
        self.client = EngramClient(api_key=api_key or config.ENGRAM_API_KEY)

    # ---- ingestion -------------------------------------------------------
    def ingest_tickets(
        self,
        tickets: list[Ticket],
        *,
        settle_seconds: float = 45.0,
        throttle: float = 0.03,
        sample_check: int = 5,
    ) -> dict[str, Any]:
        """Push tickets into the KB scope.

        Engram runs an *extraction* step on every add and only persists content
        it judges to be a durable fact, so #memories < #tickets. We avoid
        polling every run (each poll is an API call vs the 500/day free limit):
        fire the adds, confirm a small sample, then let the rest settle.
        """
        run_ids: list[str] = []
        for t in tickets:
            run = self.client.memories.add(t.as_memory(), user_id=config.KB_SCOPE)
            run_ids.append(run.run_id)
            if throttle:
                time.sleep(throttle)
        log.info("submitted %d tickets to KB '%s'", len(tickets), config.KB_SCOPE)

        sample_created = 0
        for rid in run_ids[:sample_check]:
            try:
                st = self.client.runs.wait(rid, timeout=60.0)
                sample_created += len(getattr(st, "memories_created", []) or [])
            except Exception as exc:  # noqa: BLE001
                log.debug("run %s wait failed: %s", rid[:8], exc)
        log.info("sample: %d memories from first %d tickets", sample_created, sample_check)

        if settle_seconds:
            log.debug("settling %.0fs for async extraction", settle_seconds)
            time.sleep(settle_seconds)

        return {
            "tickets_submitted": len(tickets),
            "run_ids": run_ids,
            "sample_checked": min(sample_check, len(run_ids)),
            "sample_memories_created": sample_created,
        }

    def ingest_pre_extracted(
        self,
        tickets: list[Ticket],
        *,
        user_id: str | None = None,
        batch_size: int = 25,
        topic: str = config.DEFAULT_TOPIC,
    ) -> list[str]:
        """Lossless ingestion via ``PreExtractedInput``.

        Unlike ``ingest_tickets`` (which lets Engram's LLM extraction decide what
        to keep, ~50% yield), this inserts each ticket verbatim as a memory and
        bypasses extraction entirely - so #memories == #tickets. Returns the
        created memory ids. ``topic`` must already exist in the project schema.
        """
        scope = user_id or config.KB_SCOPE
        created: list[str] = []
        for start in range(0, len(tickets), batch_size):
            batch = tickets[start : start + batch_size]
            run = self.client.memories.add(
                PreExtractedInput(
                    items=[PreExtractedItem(content=t.as_memory(), topic=topic) for t in batch]
                ),
                user_id=scope,
            )
            st = self.client.runs.wait(run.run_id, timeout=120.0)
            created += [op.memory_id for op in getattr(st, "memories_created", []) or []]
            log.info("pre-extracted batch %d-%d -> %d memories",
                     start, start + len(batch), len(st.memories_created))
        log.info("pre-extracted ingest: %d/%d tickets stored (lossless)", len(created), len(tickets))
        return created

    # ---- single-memory ops ----------------------------------------------
    def get_memory(self, memory_id: str, *, user_id: str):
        """Fetch one memory by id (e.g. to cite the source behind an answer)."""
        m = self.client.memories.get(memory_id, user_id=user_id)
        log.debug("get %s -> topic=%s", memory_id[:8], m.topic)
        return m

    def delete_memory(self, memory_id: str, *, user_id: str) -> bool:
        """Delete one memory by id (GDPR / forget-me / correcting a bad fact)."""
        self.client.memories.delete(memory_id, user_id=user_id)
        log.info("deleted memory %s from '%s'", memory_id[:8], user_id)
        return True

    def count_kb_memories(self, probe: str = "customer support order account refund") -> int:
        """Lower-bound count of retrievable KB memories (retrieval caps at 100)."""
        results = self.client.memories.search(
            query=probe,
            user_id=config.KB_SCOPE,
            retrieval_config=FetchRetrieval(limit=config.ENGRAM_MAX_LIMIT),
        )
        return len(list(results))

    # ---- recall ----------------------------------------------------------
    def recall_kb(
        self,
        query: str,
        k: int = config.KB_TOP_K,
        *,
        topics: list[str] | None = None,
        properties: dict[str, str] | None = None,
    ) -> list[Recalled]:
        return self._search(query, user_id=config.KB_SCOPE, k=k, topics=topics, properties=properties)

    def recall_customer(
        self, customer_id: str, query: str, k: int = config.CUSTOMER_TOP_K
    ) -> list[Recalled]:
        return self._search(query, user_id=customer_id, k=k)

    def recall(
        self,
        query: str,
        *,
        user_id: str,
        k: int = config.KB_TOP_K,
        topics: list[str] | None = None,
        properties: dict[str, str] | None = None,
    ) -> list[Recalled]:
        """Recall from any scope, with optional topic / property filters."""
        return self._search(query, user_id=user_id, k=k, topics=topics, properties=properties)

    def _search(
        self,
        query: str,
        *,
        user_id: str,
        k: int,
        topics: list[str] | None = None,
        properties: dict[str, str] | None = None,
    ) -> list[Recalled]:
        # `topics` restricts results to memories filed under those topic names.
        # `properties` does metadata-filtered retrieval, but requires the
        # property to be declared on a topic in the project schema (a dashboard
        # action) - otherwise the API rejects it.
        try:
            results = self.client.memories.search(
                query=query,
                user_id=user_id,
                topics=topics,
                properties=properties,
                retrieval_config=HybridRetrieval(limit=k),
            )
        except APIError as exc:
            if "not found" in str(exc).lower():  # empty scope
                log.debug("scope '%s' has no memories yet", user_id)
                return []
            raise
        out = [
            Recalled(
                content=m.content or "",
                score=float(getattr(m, "score", 0.0) or 0.0),
                char_len=len(m.content or ""),
                memory_id=getattr(m, "id", "") or "",
                topic=getattr(m, "topic", "") or "",
            )
            for m in results
        ]
        log.debug("recall '%s' on '%s' (topics=%s) -> %d hits", query[:30], user_id, topics, len(out))
        return out

    # ---- per-customer memory write --------------------------------------
    def remember_turn(self, customer_id: str, user_msg: str, bot_msg: str) -> str:
        run = self.client.memories.add(
            [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": bot_msg},
            ],
            user_id=customer_id,
        )
        log.debug("stored turn for '%s' (run %s)", customer_id, run.run_id[:8])
        return run.run_id

    def close(self) -> None:
        self.client.close()
