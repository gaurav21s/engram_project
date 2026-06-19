"""One-time ingestion of the 200 tickets into the Engram KB scope.

Idempotent via a `.ingested` marker. Use --force to ingest anyway.
"""
from __future__ import annotations

import sys

from support_bot import config
from support_bot.data import load_tickets
from support_bot.logging_setup import get_logger, setup_logging
from support_bot.memory import EngramStore

log = get_logger(__name__)


def main(force: bool | None = None) -> None:
    setup_logging()
    if force is None:
        force = "--force" in sys.argv
    config.require_keys()

    if config.INGESTED_MARKER.exists() and not force:
        log.info("already ingested (%s); use --force to override", config.INGESTED_MARKER.name)
        return

    tickets = load_tickets()
    log.info("ingesting %d tickets (Engram extracts; not every ticket yields a memory)",
             len(tickets))

    store = EngramStore()
    result = store.ingest_tickets(tickets)
    total = store.count_kb_memories()
    store.close()

    log.info("KB now holds ~%d retrievable memories", total)
    config.INGESTED_MARKER.write_text(
        f"tickets_submitted={result['tickets_submitted']}\nkb_memories={total}\n"
    )
    log.info("wrote marker %s", config.INGESTED_MARKER.name)


if __name__ == "__main__":
    main()
