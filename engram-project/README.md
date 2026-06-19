# Customer Support Bot — Engram (Weaviate) + Groq

A customer-support assistant that uses **Engram**, Weaviate's memory layer for AI
agents, for long-term memory, and **Groq** (`llama-3.3-70b-versatile`) for
generation. Grounded in a 200-row sample of a real customer-support dataset.

The headline result: **Engram cuts retrieval-context tokens by ~87% vs a
conventional vector DB** that returns raw chunks, because it distills documents
into atomic facts at ingest time. See [OBSERVATIONS_PART1.md](OBSERVATIONS_PART1.md),
and [OBSERVATIONS_PART2.md](OBSERVATIONS_PART2.md) for a head-to-head against ChromaDB.

## What it does

For every customer message the bot:

1. **Recalls** semantically similar past tickets from a shared KB scope in Engram.
2. **Recalls** the individual customer's own history (prior issues, preferences).
3. **Generates** a grounded, concise reply with Groq.
4. **Remembers** the turn by writing it back to the customer's Engram scope.

## Project structure

```
src/support_bot/
├── config.py             keys, model, scopes, pricing
├── logging_setup.py      short one-line logging  (HH:MM:SS L name | msg)
├── data/loader.py        download + cache 200 Bitext tickets (Ticket dataclass)
├── memory/engram_store.py   Engram wrapper: ingest / recall / remember
├── llm/groq_client.py    Groq wrapper with token + cost accounting
├── core/bot.py           SupportBot: recall -> prompt -> generate -> remember
├── analysis/
│   ├── tokens.py         tiktoken counter
│   ├── baseline_vdb.py   BM25 over raw chunks (conventional-VDB baseline)
│   ├── token_compare.py  Engram-vs-VDB token + latency comparison
│   └── report.py         renders OBSERVATIONS_PART1.md
├── memory/
│   ├── engram_store.py       sync wrapper (add/search/get/delete/pre-extracted)
│   ├── async_engram_store.py AsyncEngramClient - concurrent bulk ingest
│   └── chroma_store.py       ChromaDB store (raw-chunk vector DB, for comparison)
└── scripts/              ingest · evaluate · chat · features_demo · compare_chroma
app/streamlit_app.py      web chat UI
```

## Setup

Requires [`uv`](https://docs.astral.sh/uv/) and Python 3.11-3.14.

```bash
uv sync                    # installs deps + the support_bot package (editable)
```

`.env` (project root) must contain:

```
ENGRAM_API_KEY=...
GROQ_API_KEY=...
# optional: GROQ_MODEL=llama-3.3-70b-versatile  ·  LOG_LEVEL=DEBUG
```

## Run

```bash
uv run python -m support_bot.data.loader        # download + cache the 200-ticket sample
uv run python -m support_bot.scripts.ingest     # one-time: load tickets into Engram KB
uv run python -m support_bot.scripts.evaluate   # token-efficiency + memory eval -> OBSERVATIONS_PART1.md
uv run python -m support_bot.scripts.compare_chroma # Engram vs ChromaDB head-to-head -> OBSERVATIONS_PART2.md
uv run streamlit run app/streamlit_app.py       # web chat UI
uv run python -m support_bot.scripts.chat alice # terminal chat as customer "alice"
uv run python -m support_bot.scripts.features_demo  # advanced Engram features (below)
uv run python -m support_bot.scripts.memory_write_demo  # memory write before/after + forget -> PART2 §7
```

`ingest.py` writes a `.ingested` marker so re-runs don't duplicate memories or
burn the free-tier quota; use `--force` to override.

## Advanced Engram features

The MVP uses `add` / `search`. `features_demo.py` exercises the wider SDK
surface a production system needs (all against a throwaway scope, auto-cleaned):

| Feature | Method | Why it matters |
|---|---|---|
| **Lossless ingest** | `PreExtractedInput` → `store.ingest_pre_extracted` | Bypasses Engram's lossy auto-extraction (~50% yield) — stores **100%** of items verbatim. Use for a curated KB. |
| **Fetch by id** | `store.get_memory` | Cite the source memory behind an answer. |
| **Forget** | `store.delete_memory` | GDPR / "right to be forgotten" / correcting a wrong fact. |
| **Topic filter** | `store.recall(..., topics=[...])` | Restrict retrieval to a topic. |
| **Property filter** | `store.recall(..., properties={...})` | Metadata-filtered RAG — **requires a topic/property schema configured in the Engram dashboard** (the SDK can't define it; the demo shows the rejection). |
| **Concurrent ingest** | `AsyncEngramStore` (`AsyncEngramClient`) | Bulk-load with `asyncio.gather` instead of serial adds. |

Notes from live testing: the project's only configured topic is `UserKnowledge`,
so pre-extracted inserts and topic filters target it; `properties` are rejected
until a schema is configured.

## Logging

Library code uses `logging`, not `print`. Lines are compact, e.g.
`10:02:59 I core.bot | answered 'alice' [4 KB + 1 cust mems, 322 tok]`.
Set `LOG_LEVEL=DEBUG` for retrieval/latency traces.

## Key findings

Full write-up in [OBSERVATIONS_PART1.md](OBSERVATIONS_PART1.md) (and a ChromaDB
comparison in [OBSERVATIONS_PART2.md](OBSERVATIONS_PART2.md)). Highlights:

- **Engram is an extractive memory layer, not a raw vector store.** `memories.add`
  runs an LLM extraction step that keeps only durable facts and rephrases them.
- **~87% fewer context tokens** than returning raw ticket chunks (142 -> 24 tokens
  per stored item on average); summarization is paid once, at ingest time.
- **Per-customer memory is Engram's sweet spot** - it recalled a customer's order
  number, issue, and contact preference reliably across turns.
- **Trade-offs:** lossy extraction (~50% ingest yield), async/slow ingestion on
  the free tier, retrieval capped at 100, properties need a topic schema. For a
  full-fidelity KB, pair Engram with native Weaviate collections.

## Tech

- `weaviate-engram` 1.0.0 · `groq` · `streamlit` · `tiktoken` · `rank-bm25` · `pandas`
- Data: [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (200-row sample)
