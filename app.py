import streamlit as st
from router import ask

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-PDF Agent",
    page_icon="📚",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700&family=DM+Mono:wght@300;400&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

/* Dark sidebar */
section[data-testid="stSidebar"] {
    background: #0d0d0d;
    border-right: 1px solid #222;
}
section[data-testid="stSidebar"] * {
    color: #e0e0e0 !important;
}

/* Domain badge colours */
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.badge-finance { background: #1a3a2a; color: #4ade80; border: 1px solid #4ade80; }
.badge-legal   { background: #2a1a3a; color: #c084fc; border: 1px solid #c084fc; }
.badge-medical { background: #3a1a1a; color: #f87171; border: 1px solid #f87171; }

/* Chunk card */
.chunk-card {
    background: #111;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 8px;
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    line-height: 1.6;
    color: #aaa;
}
.chunk-meta {
    font-size: 0.68rem;
    color: #555;
    margin-bottom: 6px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* Chat input */
div[data-testid="stChatInput"] textarea {
    font-family: 'Syne', sans-serif;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []      # [{role, content, domain, chunks}]

# ── Layout: main chat + sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 Multi-PDF Agent")
    st.markdown("---")
    st.markdown(
        "Ask anything across three document domains:\n\n"
        "🟢 **Finance** — Tax acts, income, GST\n\n"
        "🟣 **Legal** — IPC, contracts, offences\n\n"
        "🔴 **Medical** — Diabetes, treatments, nutrition"
    )
    st.markdown("---")

    # Domain legend
    st.markdown("**Query routing is automatic.**\nThe LLM classifies your query and retrieves only from the relevant PDF.")

    st.markdown("---")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # Show last retrieved chunks in sidebar
    if st.session_state.messages:
        last = st.session_state.messages[-1]
        if last["role"] == "assistant" and last.get("chunks"):
            domain = last.get("domain", "")
            badge_class = f"badge-{domain}" if domain in ("finance", "legal", "medical") else ""
            st.markdown(f"### Retrieved Chunks")
            st.markdown(f'<span class="badge {badge_class}">{domain}</span>', unsafe_allow_html=True)
            for i, chunk in enumerate(last["chunks"], 1):
                page = chunk.metadata.get("page", "?")
                st.markdown(
                    f'<div class="chunk-card">'
                    f'<div class="chunk-meta">chunk {i} · page {page}</div>'
                    f'{chunk.page_content[:300]}{"..." if len(chunk.page_content) > 300 else ""}'
                    f'</div>',
                    unsafe_allow_html=True
                )

# ── Main chat area ─────────────────────────────────────────────────────────────
st.markdown("## Ask your documents")
st.caption("Powered by Qwen 2.5 · Supabase Vector DB · LangChain")

# Replay chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("domain"):
            domain = msg["domain"]
            badge_class = f"badge-{domain}"
            st.markdown(
                f'<span class="badge {badge_class}">{domain}</span>',
                unsafe_allow_html=True
            )
        st.markdown(msg["content"])

# ── Handle new input ───────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about finance, legal, or medical documents..."):

    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Stream assistant response
    with st.chat_message("assistant"):
        with st.spinner("Routing query and retrieving chunks..."):
            # We need to consume at least one token before showing the badge
            # so we run routing first by collecting the generator
            response_tokens = list(ask(prompt))   # runs router + retriever

        domain = ask.last_domain or ""
        chunks = ask.last_chunks or []

        # Show domain badge above answer
        if domain:
            badge_class = f"badge-{domain}"
            st.markdown(
                f'<span class="badge {badge_class}">{domain}</span>',
                unsafe_allow_html=True
            )

        # Re-stream the collected tokens for nice UX
        def token_gen():
            for t in response_tokens:
                yield t

        response_text = st.write_stream(token_gen())

    # Save to history with domain + chunks for sidebar display
    st.session_state.messages.append({
        "role":    "assistant",
        "content": response_text,
        "domain":  domain,
        "chunks":  chunks,
    })
    st.rerun()