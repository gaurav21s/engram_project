"""Streamlit chat UI for the Engram + Groq support bot.

Run:  uv run streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import streamlit as st

from support_bot import config
from support_bot.core import SupportBot
from support_bot.llm import GroqLLM
from support_bot.logging_setup import setup_logging
from support_bot.memory import EngramStore

setup_logging()
st.set_page_config(page_title="Engram Support Bot", page_icon="🎫", layout="centered")


@st.cache_resource(show_spinner=False)
def get_bot() -> tuple[SupportBot, GroqLLM, EngramStore, int]:
    config.require_keys()
    store = EngramStore()
    llm = GroqLLM()
    bot = SupportBot(store, llm)
    return bot, llm, store, store.count_kb_memories()


bot, llm, store, kb_size = get_bot()

with st.sidebar:
    st.header("🎫 Engram Support Bot")
    st.caption("Engram (Weaviate) memory + Groq LLM")
    customer_id = st.text_input("Customer ID", value="web_user")
    st.metric("KB memories", f"~{kb_size}")
    u = llm.usage
    st.metric("Session tokens", f"{u.total_tokens:,}")
    st.caption(f"{u.calls} calls · ${u.cost_usd:.5f}")
    if st.button("🧠 What does Engram remember about me?"):
        hits = store.recall_customer(customer_id, "everything about this customer", k=10)
        if hits:
            for h in hits:
                st.write(f"• _{h.content}_ ({h.score:.2f})")
        else:
            st.info("No memories for this customer yet.")
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.title("Customer Support")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("meta"):
            with st.expander(m["meta"]["label"]):
                for line in m["meta"]["lines"]:
                    st.write(line)

if prompt := st.chat_input("Ask a support question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recalling memory + thinking..."):
            r = bot.answer(customer_id, prompt)
        st.markdown(r.answer)
        lines = [f"**KB recalled ({len(r.kb_hits)}):**"]
        lines += [f"• ({h.score:.2f}) {h.content}" for h in r.kb_hits]
        if r.customer_hits:
            lines.append(f"**Customer memory ({len(r.customer_hits)}):**")
            lines += [f"• ({h.score:.2f}) {h.content}" for h in r.customer_hits]
        meta = {
            "label": f"🔎 {len(r.kb_hits)} KB + {len(r.customer_hits)} customer "
                     f"memories · {r.usage['total_tokens']} tokens · {r.usage['latency_s']}s",
            "lines": lines,
        }
        with st.expander(meta["label"]):
            for line in lines:
                st.write(line)
    st.session_state.messages.append({"role": "assistant", "content": r.answer, "meta": meta})
