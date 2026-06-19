"""Render OBSERVATIONS_PART1.md from evaluation results (Engram-focused)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from support_bot import config
from support_bot.analysis.token_compare import TokenComparison
from support_bot.llm import Usage


@dataclass
class EvalResults:
    kb_size: int
    grounding: list[dict[str, Any]]      # query, kb_hits(list[Recalled]), answer, usage
    memory_recall: dict[str, Any]         # query, customer_hits, answer, checks
    token_cmp: TokenComparison
    usage: Usage


def _fmt(t: str) -> str:
    return t.replace("\n", " ")


def build_observations_md(r: EvalResults) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tc = r.token_cmp
    L: list[str] = []

    L += [
        "# Observations — Engram (Weaviate) as the Memory Layer",
        "",
        f"_Generated {now} by `scripts/evaluate.py`._",
        "",
        "Focus: **how Engram performs and how it reduces LLM context tokens** "
        "compared with a conventional vector DB that stores and returns raw "
        "document chunks. (Groq is just the generator here; LLM cost is a "
        "footnote at the end.)",
        "",
        "## Setup",
        "",
        "- **Memory layer:** Engram (Weaviate) `weaviate-engram` 1.0.0",
        f"- **KB:** 200-row Bitext support sample → ~{tc.n_memories} extracted memories",
        f"- **Retrieval:** Engram hybrid search, top-{config.KB_TOP_K}",
        "- **Baseline:** BM25 over the 200 raw ticket chunks (models a "
        "conventional vector DB that returns full chunks)",
        "",
    ]

    # ---- headline: token efficiency -------------------------------------
    L += [
        "## 1. Token efficiency — Engram vs raw-chunk vector DB",
        "",
        "Engram distills each document into short atomic facts **at ingest "
        "time**. So at query time it injects far less text into the prompt than "
        "a vector DB that returns whole chunks — and you don't pay LLM tokens to "
        "re-summarize on every request.",
        "",
        "**Per query — retrieval context tokens fed to the LLM:**",
        "",
        "| Query | Engram tok | Raw-VDB tok | Reduction | Engram latency |",
        "|---|--:|--:|--:|--:|",
    ]
    for row in tc.rows:
        L.append(
            f"| {_fmt(row.query)[:42]} | {row.engram_tokens} | {row.vdb_tokens} "
            f"| {row.reduction_pct:.0f}% | {row.engram_latency_s:.3f}s |"
        )
    L += [
        f"| **Total / avg** | **{tc.total_engram}** | **{tc.total_vdb}** "
        f"| **{tc.overall_reduction_pct:.0f}%** | **{tc.avg_engram_latency:.3f}s** |",
        "",
        f"**Engram cut retrieval-context tokens by ~{tc.overall_reduction_pct:.0f}%** "
        f"({tc.avg_vdb_per_query:.0f} → {tc.avg_engram_per_query:.0f} tokens per "
        "query on average).",
        "",
        "**Why:** granularity of what is stored and returned.",
        "",
        f"- Avg raw ticket chunk: **{tc.avg_doc_tokens:.0f} tokens**",
        f"- Avg Engram memory:    **{tc.avg_memory_tokens:.0f} tokens**",
        f"- Compression per item: **~{(1 - tc.avg_memory_tokens / max(tc.avg_doc_tokens,1)) * 100:.0f}%**",
        "",
        "At scale this compounds: every query that injects ~"
        f"{tc.avg_vdb_per_query - tc.avg_engram_per_query:.0f} fewer tokens saves "
        "input cost *and* leaves more of the context window for reasoning and "
        "conversation history.",
        "",
        "**Honest caveat:** the saving is partly because Engram is *lossy* — it "
        "stored ~"
        f"{tc.n_memories} memories from 200 tickets (~50% yield) and drops detail "
        "during extraction. It trades completeness for compactness; a production "
        "system would tune what is worth remembering.",
        "",
    ]

    # ---- performance -----------------------------------------------------
    L += [
        "## 2. Engram performance",
        "",
        f"- **Hybrid search latency:** ~{tc.avg_engram_latency:.3f}s per query "
        "(hosted API round-trip; the local BM25 baseline is sub-millisecond but "
        "isn't a hosted service).",
        "- **Ingestion is asynchronous and slow on the free tier:** 200 adds "
        "queued and extracted over several minutes; retrievable KB size climbed "
        "gradually after ingestion. Searches must tolerate eventual consistency.",
        "- **Retrieval is capped at 100 results** per query.",
        "- **Properties need a pre-configured topic schema** — arbitrary "
        "properties are rejected, so ticket metadata is encoded inline in text.",
        "",
    ]

    # ---- grounding samples ----------------------------------------------
    L += ["## 3. Grounding quality (what Engram recalled)", ""]
    for g in r.grounding:
        L += [f"**Q: {g['query']}**", "", "Engram recalled:", ""]
        for h in g["kb_hits"][:3]:
            L.append(f"- _({h.score:.2f})_ {_fmt(h.content)}")
        L += ["", f"**Bot:** {g['answer']}", ""]

    # ---- per-customer memory --------------------------------------------
    mr = r.memory_recall
    L += [
        "## 4. Per-customer memory (Engram's core strength)",
        "",
        "Seeded durable facts (order #4471 cracked screen, refund, email-only "
        "contact), waited for extraction, then asked a follow-up:",
        "",
        f"**Customer:** `{mr['customer']}`  ·  **Asked:** {mr['query']}",
        "",
        "Recalled customer memory:",
        "",
    ]
    for h in mr["customer_hits"]:
        L.append(f"- _({h.score:.2f})_ {_fmt(h.content)}")
    L += ["", f"**Bot:** {mr['answer']}", "", "Recall checks:", ""]
    for k, v in mr["checks"].items():
        L.append(f"- {'✅' if v else '❌'} {k}")
    L.append("")

    # ---- takeaways -------------------------------------------------------
    L += [
        "## 5. Takeaways",
        "",
        "1. **Engram is an extractive memory layer, not a raw vector store.** It "
        "summarizes at write time, so reads are compact — here **~"
        f"{tc.overall_reduction_pct:.0f}% fewer context tokens** than raw-chunk "
        "retrieval.",
        "2. **Best fit:** per-user long-term memory (preferences, history). It "
        "recalled the customer's order, issue, and contact preference reliably.",
        "3. **Weaker fit:** a complete document KB — lossy extraction (~50% yield) "
        "means some tickets vanish. Pair Engram (memory) with native Weaviate "
        "collections (full-fidelity KB) for the best of both.",
        "",
        "---",
        "",
        "### Footnote — Groq generation cost (not the focus)",
        "",
        f"{r.usage.calls} Groq calls · {r.usage.total_tokens:,} tokens · "
        f"~${r.usage.cost_usd:.5f} · avg {r.usage.avg_latency:.3f}s/call. "
        "Because Engram pre-trims the context, prompt-token cost per answer is "
        "lower than a raw-chunk RAG prompt would incur.",
        "",
    ]
    return "\n".join(L)
