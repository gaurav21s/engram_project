# Observations — Engram (Weaviate) as the Memory Layer

_Generated 2026-06-18 04:33 UTC by `scripts/evaluate.py`._

Focus: **how Engram performs and how it reduces LLM context tokens** compared with a conventional vector DB that stores and returns raw document chunks. (Groq is just the generator here; LLM cost is a footnote at the end.)

## Setup

- **Memory layer:** Engram (Weaviate) `weaviate-engram` 1.0.0
- **KB:** 200-row Bitext support sample → ~52 extracted memories
- **Retrieval:** Engram hybrid search, top-4
- **Baseline:** BM25 over the 200 raw ticket chunks

## 1. Token efficiency — Engram vs raw-chunk BM25

Engram distills each document into short atomic facts **at ingest time**. So at query time it injects far less text into the prompt than a BM25 that returns whole chunks — and you don't pay LLM tokens to re-summarize on every request.

**Per query — retrieval context tokens fed to the LLM:**

| Query | Engram tok | Raw-BM25 tok | Reduction | Engram latency |
|---|--:|--:|--:|--:|
| I want to cancel my order, how do I do tha | 82 | 508 | 84% | 0.262s |
| How can I get a refund for an item I never | 104 | 1412 | 93% | 0.261s |
| I need a copy of the invoice for my last p | 111 | 689 | 84% | 0.381s |
| I'm trying to reach a human agent but can' | 103 | 622 | 83% | 0.261s |
| Where is my delivery? It's late. | 74 | 503 | 85% | 0.255s |
| How do I unsubscribe from your newsletter? | 80 | 442 | 82% | 0.262s |
| **Total / avg** | **554** | **4176** | **87%** | **0.280s** |

**Engram cut retrieval-context tokens by ~87%** (696 → 92 tokens per query on average).

**Why:** granularity of what is stored and returned.

- Avg raw ticket chunk: **142 tokens**
- Avg Engram memory:    **24 tokens**
- Compression per item: **~83%**

At scale this compounds: every query that injects ~604 fewer tokens saves input cost *and* leaves more of the context window for reasoning and conversation history.

**Honest caveat:** the saving is partly because Engram is *lossy* — it stored ~52 memories from 200 tickets (~50% yield) and drops detail during extraction. It trades completeness for compactness; a production system would tune what is worth remembering.

## 2. Engram performance

- **Hybrid search latency:** ~0.280s per query (hosted API round-trip; the local BM25 baseline is sub-millisecond but isn't a hosted service).
- **Ingestion is asynchronous and slow on the free tier:** 200 adds queued and extracted over several minutes; retrievable KB size climbed gradually after ingestion. Searches must tolerate eventual consistency.
- **Retrieval is capped at 100 results** per query.
- **Properties need a pre-configured topic schema** — arbitrary properties are rejected, so ticket metadata is encoded inline in text.

## 3. Grounding quality (what Engram recalled)

**Q: I want to cancel my order, how do I do that?**

Engram recalled:

- _(0.93)_ User wants to switch an item in order {{Order Number}} (i.e., make specific changes to the order).
- _(0.81)_ Support ticket T0161 is categorized as ORDER with intent cancel_order.
- _(0.57)_ User wants to cancel their newsletter subscription and view its status, and they need to provide their email address or other subscription details to process the cancellation.

**Bot:** To cancel your order {{Order Number}}, I've checked our system and found a similar case (T0161) where an order was cancelled. Please confirm you'd like to proceed with cancellation. If so, I'll guide you through the next steps.

**Q: How can I get a refund for an item I never received?**

Engram recalled:

- _(0.80)_ User (ticket T0181, category REFUND, intent track_refund) asked to see the status of their compensation. They previously requested a refund for a damaged item, expect a restitution of {{Refund Amount}} dollars, and are currently waiting for the rebate.
- _(0.74)_ User wants to switch an item in order {{Order Number}} (i.e., make specific changes to the order).
- _(0.69)_ User paid {{Currency Symbol}}{{Refund Amount}} for an order.

**Bot:** To process your refund, could you please provide the order number for the item you never received? This will help me look into the issue and assist you further.

**Q: I need a copy of the invoice for my last purchase.**

Engram recalled:

- _(0.77)_ The user wants to see the shipping options for a product they intend to purchase.
- _(0.71)_ User wants assistance locating invoice #00108.
- _(0.67)_ The user has invoice #12588 and does not know how to download it, requesting instructions.

**Bot:** To download a copy of your invoice for order {{Order Number}}, please log in to your account, go to the "Billing" section, locate the invoice, and click the download button. If you have any issues, feel free to reply and we'll be happy to help.

**Q: I'm trying to reach a human agent but can't find how.**

Engram recalled:

- _(0.73)_ The user wants to switch their account to a Pro account but does not know how to do so.
- _(0.67)_ User (ticket T0048) is requesting assistance to locate a bill from {{Person Name}} and does not know how to download the bills.
- _(0.58)_ The user intends to submit feedback for a service and is seeking instructions on how to do so.

**Bot:** I'm happy to help you. Unfortunately, our knowledge base doesn't cover this topic. I can offer to escalate your issue to a human agent who can assist you directly. Would you like me to do that?

**Q: Where is my delivery? It's late.**

Engram recalled:

- _(1.00)_ User wants shipping to {{Delivery City}}
- _(0.63)_ The user's support ticket ID is T0166, categorized under PAYMENT with intent payment_issue.
- _(0.62)_ The user was instructed to log into the website, go to the "Refunds" or "Track My Refund" section, and view the status of the refund.

**Bot:** I've checked on your order {{Order Number}}. Since you're waiting for delivery in {{Delivery City}}, I recommend tracking it through our website. If you have concerns, feel free to share and I'll be happy to help. By the way, I see you've had a payment issue in the past (T0166), but it seems unrelated to this. Let me know how I can assist you further.

**Q: How do I unsubscribe from your newsletter?**

Engram recalled:

- _(0.78)_ The user expressed a desire to receive the company's newsletter.
- _(0.78)_ User wants to cancel their newsletter subscription and view its status, and they need to provide their email address or other subscription details to process the cancellation.
- _(0.62)_ The user intends to submit feedback for a service and is seeking instructions on how to do so.

**Bot:** To cancel your newsletter subscription, please provide your email address or other subscription details so we can assist you with the process. We'll be happy to help you unsubscribe and confirm the status of your cancellation.

## 4. Per-customer memory (Engram's core strength)

Seeded durable facts (order #4471 cracked screen, refund, email-only contact), waited for extraction, then asked a follow-up:

**Customer:** `cust_sarah_demo`  ·  **Asked:** Hi again - any update on my issue? And remind me how you'll reach me.

Recalled customer memory:

- _(1.00)_ The assistant will reach the user via email.
- _(0.29)_ The user can check the refund status by logging in and visiting the "Refunds" section.
- _(0.28)_ The user is requesting a refund for order 4471 due to damage, and the refund is still being processed.
- _(0.15)_ User prefers to be contacted only by email at sarah.chen@example.com and not by phone because they work night shifts.

**Bot:** Hi Sarah, I've checked on your refund for order {{Order Number}} and it's still being processed. You can also view the status by logging in and visiting the "Refunds" section. I'll reach out to you via email at sarah.chen@example.com with any updates, as per your preference.

Recall checks:

- ✅ order #4471
- ✅ refund / damage
- ✅ email contact preference

## 5. Takeaways

1. **Engram is an extractive memory layer, not a raw vector store.** It summarizes at write time, so reads are compact — here **~87% fewer context tokens** than raw-chunk retrieval.
2. **Best fit:** per-user long-term memory (preferences, history). It recalled the customer's order, issue, and contact preference reliably.
3. **Weaker fit:** a complete document KB — lossy extraction (~50% yield) means some tickets vanish. Pair Engram (memory) with native Weaviate collections (full-fidelity KB) for the best of both.

---

### Footnote — Groq generation cost (not the focus)

9 Groq calls · 3,349 tokens · ~$0.00207 · avg 0.236s/call. Because Engram pre-trims the context, prompt-token cost per answer is lower than a raw-chunk RAG prompt would incur.
