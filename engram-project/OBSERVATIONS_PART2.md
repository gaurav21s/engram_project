# Observations Part 2 — Engram vs ChromaDB (same data, same questions)

_Generated 2026-06-19 07:07 UTC by `scripts/compare_chroma.py`._

Identical setup on both sides — same 200 Bitext tickets, same 6 support questions, same LLM (Groq `llama-3.3-70b-versatile`), same prompt, top-4 retrieval. **The only variable is the retrieval backend.**

| | **Engram (Weaviate)** | **ChromaDB** |
|---|---|---|
| Model | extractive memory layer | conventional vector DB |
| Stores | distilled atomic *facts* | raw document *chunks* |
| Embeddings | server-side (managed) | local ONNX MiniLM (this run) |
| Items stored | ~52 (from 200, ~50% yield) | 200 (100% of 200) |
| Hosting | hosted API (rate-limited) | in-process / self-hosted |

## 1. Ingestion

| | Engram | Chroma |
|---|--:|--:|
| Items retained | ~52 / 200 | 200 / 200 |
| Ingest time | minutes (async, free tier) | 24.11s (local) |
| Completeness | lossy (drops ~50%) | full fidelity |

Engram's async extraction trickled the 200 tickets in over several minutes and kept only what it judged memory-worthy. Chroma embedded and stored all 200 locally in 24.11s.

## 2. Token usage (the headline)

Per-query **retrieval-context tokens** (the retrieved text) and **full prompt tokens** sent to Groq:

| Query | Engram ctx | Chroma ctx | Engram prompt | Chroma prompt |
|---|--:|--:|--:|--:|
| I want to cancel my order, how do  | 82 | 852 | 278 | 1048 |
| How can I get a refund for an item | 104 | 1135 | 300 | 1331 |
| I need a copy of the invoice for m | 111 | 398 | 306 | 593 |
| I'm trying to reach a human agent  | 103 | 538 | 300 | 735 |
| Where is my delivery? It's late. | 74 | 849 | 266 | 1041 |
| How do I unsubscribe from your new | 80 | 491 | 271 | 682 |
| **Total** | **554** | **4263** | **1721** | **5430** |

- **Retrieval context:** Engram 554 vs Chroma 4263 tokens → Engram uses **~87% fewer**.
- **Full prompt tokens:** Engram 1721 vs Chroma 5430 → **~68% fewer** input tokens to the LLM.
- **Total tokens (in+out):** Engram 2002 vs Chroma 5770.
- **Est. Groq cost (6 queries):** Engram $0.00124 vs Chroma $0.00347.

Why: Chroma returns whole raw tickets (verbose, with placeholders and boilerplate); Engram returns one-line distilled facts. Engram paid that summarization cost once, at ingest.

## 3. Performance / latency

| | Engram | Chroma |
|---|--:|--:|
| Avg retrieval latency | 0.352s (hosted API) | 0.1662s (local) |
| Avg generation latency | 0.309s | 0.258s |
| Avg completion tokens | 47 | 57 |

Chroma retrieval runs locally; its latency here is dominated by embedding the query on CPU (ONNX MiniLM, ~0.15s) - still faster than Engram's hosted network round-trip, and it would drop further with a GPU or a precomputed-embedding setup. Generation latency is comparable (same model); Chroma's larger prompts cost marginally more time and tokens.

## 4. Answer comparison (same question, both backends)

### Q: I want to cancel my order, how do I do that?

**Engram-backed** (82 ctx tok):

> To cancel your order {{Order Number}}, I've checked our system and found a similar issue in ticket T0161. Please let me know if you'd like to proceed with cancellation, and I'll guide you through the next steps.

**Chroma-backed** (852 ctx tok):

> To cancel your order, please sign in to your account, navigate to the order details section, and locate the order with number {{Order Number}}. Then, select the option to cancel the order and follow any additional instructions. If you need help, our support team is available during {{Customer Support Hours}} at {{Customer Support Phone Number}} or via Live Chat on our {{Website URL}}.

### Q: How can I get a refund for an item I never received?

**Engram-backed** (104 ctx tok):

> To process your refund, could you please provide the order number for the item you never received? This will help me look into the issue and assist you further.

**Chroma-backed** (1135 ctx tok):

> You're eligible for a refund if you haven't received your item. Please provide me with your {{Order Number}} so I can assist you further. I'll guide you through the next steps to initiate your refund.

### Q: I need a copy of the invoice for my last purchase.

**Engram-backed** (111 ctx tok):

> To download a copy of your invoice for order {{Order Number}}, please log in to your account, go to the "Billing" section, locate the invoice, and click the download button. If you have any issues, feel free to contact us for assistance.

**Chroma-backed** (398 ctx tok):

> I'd be happy to help you with that. To retrieve your invoice, could you please provide me with the invoice number or the order number {{Order Number}}? I'll guide you through the process of accessing and downloading it.

### Q: I'm trying to reach a human agent but can't find how.

**Engram-backed** (103 ctx tok):

> I'd be happy to help you reach a human agent. However, I couldn't find any information in our knowledge base that matches your request. I can offer to escalate your issue to a human agent who can assist you further. Would you like me to do that?

**Chroma-backed** (538 ctx tok):

> To connect with a human agent, please visit our website, click on "Contact Us," and select the "Chat Now" option. Fill in your name, email, and a brief message, then press "Start Chat." If you need help with your {{Order Number}}, please include those details. I'm here to assist you further if you have any issues.

### Q: Where is my delivery? It's late.

**Engram-backed** (74 ctx tok):

> I've checked on your order {{Order Number}}. Since you're in {{Delivery City}}, I recommend tracking it through our website. If you have concerns, I can help you look into it further. Would you like me to check the status?

**Chroma-backed** (849 ctx tok):

> I'm sorry to hear your delivery is late. Can you please provide me with your order number, {{Order Number}}, so I can look into this further and provide an update on the status of your delivery?

### Q: How do I unsubscribe from your newsletter?

**Engram-backed** (80 ctx tok):

> To cancel your newsletter subscription, please provide your email address or other subscription details so we can assist you with the process. We'll be happy to help you unsubscribe and confirm the status of your cancellation.

**Chroma-backed** (491 ctx tok):

> I'd be happy to help you unsubscribe from our newsletter. To proceed with the cancellation, could you please provide me with your email address or any other relevant information associated with your subscription? This will help me locate your account and ensure a smooth cancellation process.

## 5. Other important differences

| Dimension | Engram | ChromaDB |
|---|---|---|
| Primary purpose | agent **memory** (per-user facts, consolidation) | document **retrieval** |
| Data granularity | extracted facts (lossy, compact) | raw chunks (complete, verbose) |
| Per-user memory | first-class (`user_id` scopes) | DIY (metadata filter + app logic) |
| Consolidation / updates | automatic (merges, supersedes) | none (manual upsert) |
| Writes | async extraction (eventual) | synchronous, immediate |
| Embeddings/infra | fully managed | you pick model + host the DB |
| Context-token cost | low (distilled) | higher (full chunks) |
| Completeness / recall | lossy | full fidelity |
| Ops | hosted, rate-limited (500/day free) | self-managed, no quota |

## 6. Verdict — they solve different problems

- **Chroma** wins when you need **complete, faithful retrieval** of a document corpus: 100% of tickets stored, instant local ingestion, no quota, full chunks for maximally grounded answers. The cost is more context tokens per query and no built-in memory semantics.
- **Engram** wins as a **memory layer**: ~68% fewer prompt tokens, per-user fact recall, and automatic consolidation — at the price of lossy ingestion and a hosted-API dependency.

**For a production support bot, use both:** Chroma (or Weaviate) as the full-fidelity knowledge base, and Engram as per-customer memory. This project's MVP already mirrors that split — Part 2 just quantifies why the KB half is better served by a raw-chunk vector DB.

<!-- memory-write-demo -->
## 7. Live memory write — before vs after (Engram write path)

_Generated 2026-06-19 14:29 UTC by `scripts/memory_write_demo.py`._

One customer (`cust_jordan_demo`). We recall their memory, send a single new message, let Engram extract, then recall again — showing exactly what the write turned into.

**Customer message:**

> Hi, this is Jordan Blake, I'm a Premium member. My order #8842 (a laptop) arrived with a dead battery and I'd like a replacement, not a refund. Please contact me on WhatsApp at +1-555-0142, and note I'm only available in the evenings.

**Bot reply:**

> Hi Jordan, sorry to hear your laptop arrived with a dead battery. I've located your order #8842. I'll help you with a replacement. I'll note your WhatsApp contact preference and availability. Someone will reach out to you this evening to discuss the next steps.

### BEFORE — what Engram stored

_0 memories — clean slate, Engram knew nothing about this customer._

### AFTER — Engram extracted & stored 8 facts from that one message

- _(0.50)_ The product in order #8842 is a laptop.
- _(0.38)_ The user's name is Jordan Blake.
- _(0.20)_ Jordan Blake is a Premium member.
- _(0.18)_ Jordan Blake requests a replacement for the laptop rather than a refund.
- _(0.17)_ Jordan Blake's order number is #8842.
- _(0.10)_ The laptop from order #8842 arrived with a dead battery.
- _(0.05)_ Jordan Blake prefers to be contacted via WhatsApp at +1-555-0142.
- _(0.00)_ Jordan Blake is only available in the evenings.

Note how Engram turned one free-text message into separate, normalized facts (identity, membership tier, the order + defect, the desired resolution, and contact preference) — that is the write path doing its extraction.

### FORGET — delete one fact (compliance / deletable per user)

Deleted the contact-number memory (`9b5c813c-114…`):

> _Jordan Blake prefers to be contacted via WhatsApp at +1-555-0142._

A re-recall confirms it is gone — **7 facts remain**:

- _(0.50)_ The product in order #8842 is a laptop.
- _(0.38)_ The user's name is Jordan Blake.
- _(0.20)_ Jordan Blake is a Premium member.
- _(0.18)_ Jordan Blake requests a replacement for the laptop rather than a refund.
- _(0.17)_ Jordan Blake's order number is #8842.
- _(0.10)_ The laptop from order #8842 arrived with a dead battery.
- _(0.00)_ Jordan Blake is only available in the evenings.

