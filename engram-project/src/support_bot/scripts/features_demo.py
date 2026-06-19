"""Showcase the broader Engram SDK surface a production system would use.

Runs against a throwaway demo scope (cleaned up at the end) so it is safe to
re-run and never touches the real KB. Demonstrates:

  1. PreExtractedInput  - lossless ingest (bypasses ~50% extraction loss)
  2. memories.get        - fetch a memory by id
  3. topic-filtered search
  4. property-filtered search (and why it needs a schema)
  5. memories.delete     - forget a specific memory (GDPR / correction)
  6. AsyncEngramClient   - concurrent bulk ingest vs the sync path

Usage:  uv run python -m support_bot.scripts.features_demo
"""
from __future__ import annotations

import asyncio
import time

from engram.errors import APIError

from support_bot import config
from support_bot.data import load_tickets
from support_bot.logging_setup import get_logger, setup_logging
from support_bot.memory import AsyncEngramStore, EngramStore

log = get_logger(__name__)

DEMO_SCOPE = "feature_demo"
ASYNC_SCOPE = "feature_demo_async"


def banner(n: int, title: str) -> None:
    print(f"\n{'=' * 64}\n{n}. {title}\n{'=' * 64}")


def main() -> None:
    setup_logging()
    config.require_keys()
    tickets = load_tickets()[:20]
    store = EngramStore()

    # 1) Lossless ingest via PreExtractedInput -------------------------------
    banner(1, "PreExtractedInput - lossless ingest (no extraction drop)")
    created = store.ingest_pre_extracted(tickets, user_id=DEMO_SCOPE)
    print(f"Submitted {len(tickets)} tickets -> stored {len(created)} memories "
          f"({100 * len(created) / len(tickets):.0f}% retained; auto-extraction "
          f"keeps only ~50%).")

    # 2) memories.get by id --------------------------------------------------
    banner(2, "memories.get - fetch one memory by id")
    sample_id = created[0]
    m = store.get_memory(sample_id, user_id=DEMO_SCOPE)
    print(f"id={m.id[:12]} topic={m.topic}\n  content: {m.content[:90]}")

    # 3) topic-filtered search ----------------------------------------------
    banner(3, "topic-filtered search")
    hits = store.recall("how do I get my money back", user_id=DEMO_SCOPE,
                        topics=[config.DEFAULT_TOPIC])
    print(f"topics=['{config.DEFAULT_TOPIC}'] -> {len(hits)} hits")
    for h in hits[:3]:
        print(f"  ({h.score:.2f}) [{h.topic}] {h.content[:70]}")
    miss = store.recall("refund", user_id=DEMO_SCOPE, topics=["nonexistent_topic"])
    print(f"topics=['nonexistent_topic'] -> {len(miss)} hits (unconfigured topic filters everything out)")

    # 4) property-filtered search -------------------------------------------
    banner(4, "property-filtered search (needs a topic schema)")
    try:
        store.recall("refund", user_id=DEMO_SCOPE, properties={"category": "REFUND"})
        print("property filter worked (a property schema must be configured)")
    except APIError as exc:
        print(f"property filter rejected: {str(exc)[:90]}")
        print("-> properties must be declared on a topic in the project schema "
              "(a dashboard action; not an SDK call).")

    # 5) delete a specific memory -------------------------------------------
    banner(5, "memories.delete - forget one memory (GDPR / correction)")
    store.delete_memory(sample_id, user_id=DEMO_SCOPE)
    try:
        store.get_memory(sample_id, user_id=DEMO_SCOPE)
        print("still present?!")
    except APIError as exc:
        print(f"get after delete -> {str(exc)[:70]} (gone, as expected)")

    # 6) Async concurrent ingest --------------------------------------------
    banner(6, "AsyncEngramClient - concurrent bulk ingest")
    t0 = time.perf_counter()
    aids = asyncio.run(_async_ingest(tickets, ASYNC_SCOPE))
    dt = time.perf_counter() - t0
    print(f"async stored {len(aids)} memories in {dt:.1f}s (batches run concurrently)")

    # cleanup ----------------------------------------------------------------
    banner(7, "cleanup (delete demo scopes' memories)")
    sync_ids = set(created)
    deleted = 0
    for mid in created[1:] + aids:  # created[0] already deleted in step 5
        try:
            store.delete_memory(mid, user_id=DEMO_SCOPE if mid in sync_ids else ASYNC_SCOPE)
            deleted += 1
        except APIError:
            pass
    store.close()
    print(f"deleted {deleted} demo memories. Done.")


async def _async_ingest(tickets, scope: str) -> list[str]:
    """Self-contained async ingest: open client, bulk-load, close - one loop."""
    astore = AsyncEngramStore(concurrency=8)
    try:
        return await astore.ingest_pre_extracted(tickets, user_id=scope)
    finally:
        await astore.aclose()


if __name__ == "__main__":
    main()
