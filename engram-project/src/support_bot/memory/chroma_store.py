"""ChromaDB store — a conventional vector DB over the raw 200 tickets.

This is the comparison point for Engram. Where Engram *extracts* distilled
facts at ingest time, Chroma stores each ticket as a raw document chunk and
returns those full chunks at query time. Same retrieve() shape (`Recalled`) so
the bot pipeline is identical apart from the backing store.

Embeddings use Chroma's default local model (ONNX all-MiniLM-L6-v2) — no API
key, runs offline after the first model download.
"""
from __future__ import annotations

import chromadb

from support_bot.data import Ticket
from support_bot.logging_setup import get_logger
from support_bot.memory.engram_store import Recalled

log = get_logger(__name__)


class ChromaStore:
    def __init__(self, collection_name: str = "support_kb") -> None:
        # Ephemeral (in-memory): ingestion is local + fast, so we just rebuild.
        self.client = chromadb.EphemeralClient()
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def ingest(self, tickets: list[Ticket]) -> int:
        """Store every ticket as a raw document chunk. Returns #stored (== #tickets)."""
        self.collection.add(
            ids=[t.ticket_id for t in tickets],
            documents=[t.as_document() for t in tickets],
            metadatas=[{"category": t.category, "intent": t.intent} for t in tickets],
        )
        n = self.collection.count()
        log.info("chroma ingested %d/%d tickets (lossless, local embeddings)", n, len(tickets))
        return n

    def retrieve(self, query: str, k: int) -> list[Recalled]:
        res = self.collection.query(query_texts=[query], n_results=k)
        docs = res["documents"][0]
        dists = res["distances"][0]
        metas = res["metadatas"][0]
        out = [
            Recalled(
                content=doc,
                score=1.0 - float(dist),          # cosine distance -> similarity
                char_len=len(doc),
                memory_id=res["ids"][0][i],
                topic=metas[i].get("category", "") if metas else "",
            )
            for i, (doc, dist) in enumerate(zip(docs, dists))
        ]
        log.debug("chroma retrieve '%s' -> %d hits", query[:30], len(out))
        return out
