"""Compare retrieval-context token usage: Engram vs a raw-chunk vector DB.

For each query we measure the tokens that would be injected into the LLM prompt
by:
  * Engram      - the top-k distilled memory statements it recalls;
  * Raw-VDB     - the top-k full ticket chunks a conventional vector DB returns.

Engram does its summarization once at ingest time, so every query thereafter
pays a smaller context-token bill. This module quantifies that saving.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from support_bot import config
from support_bot.analysis.baseline_vdb import RawChunkVDB
from support_bot.analysis.tokens import count_many, count_tokens
from support_bot.data import Ticket
from support_bot.logging_setup import get_logger
from support_bot.memory import EngramStore

log = get_logger(__name__)


@dataclass
class QueryRow:
    query: str
    engram_tokens: int
    vdb_tokens: int
    engram_hits: int
    vdb_hits: int
    engram_latency_s: float = 0.0  # hosted Engram hybrid search (network round-trip)

    @property
    def reduction_pct(self) -> float:
        if self.vdb_tokens == 0:
            return 0.0
        return (1 - self.engram_tokens / self.vdb_tokens) * 100


@dataclass
class TokenComparison:
    rows: list[QueryRow] = field(default_factory=list)
    # corpus-level stats
    n_tickets: int = 0
    n_memories: int = 0
    avg_doc_tokens: float = 0.0
    avg_memory_tokens: float = 0.0

    @property
    def avg_engram_latency(self) -> float:
        lat = [r.engram_latency_s for r in self.rows if r.engram_latency_s]
        return sum(lat) / len(lat) if lat else 0.0

    @property
    def total_engram(self) -> int:
        return sum(r.engram_tokens for r in self.rows)

    @property
    def total_vdb(self) -> int:
        return sum(r.vdb_tokens for r in self.rows)

    @property
    def overall_reduction_pct(self) -> float:
        if self.total_vdb == 0:
            return 0.0
        return (1 - self.total_engram / self.total_vdb) * 100

    @property
    def avg_engram_per_query(self) -> float:
        return self.total_engram / len(self.rows) if self.rows else 0.0

    @property
    def avg_vdb_per_query(self) -> float:
        return self.total_vdb / len(self.rows) if self.rows else 0.0


def compare_token_usage(
    store: EngramStore,
    tickets: list[Ticket],
    queries: list[str],
    k: int = config.KB_TOP_K,
) -> TokenComparison:
    vdb = RawChunkVDB(tickets)
    cmp = TokenComparison(n_tickets=len(tickets))

    # Corpus granularity: distilled memory vs raw document size.
    sample = store.recall_kb("customer support order account refund payment invoice", k=config.ENGRAM_MAX_LIMIT)
    cmp.n_memories = len(sample)
    if sample:
        cmp.avg_memory_tokens = count_many([m.content for m in sample]) / len(sample)
    cmp.avg_doc_tokens = count_many([t.as_document() for t in tickets]) / len(tickets)

    for q in queries:
        t0 = time.perf_counter()
        eng = store.recall_kb(q, k=k)
        engram_latency = time.perf_counter() - t0
        raw = vdb.retrieve(q, k=k)
        row = QueryRow(
            query=q,
            engram_tokens=count_many([m.content for m in eng]),
            vdb_tokens=count_many(raw),
            engram_hits=len(eng),
            vdb_hits=len(raw),
            engram_latency_s=round(engram_latency, 3),
        )
        cmp.rows.append(row)
        log.info("token cmp '%s': engram=%d vdb=%d (-%.0f%%)",
                 q[:28], row.engram_tokens, row.vdb_tokens, row.reduction_pct)

    return cmp
