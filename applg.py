"""
app.py
------
Streamlit UI — Multi-domain RAG.
- LIVE: two-column layout while streaming (thinking left | answer right)
- Thinking panel vanishes once answer is complete
- History: answer + inline refs only (no thinking shown)
- Sidebar: retrieved chunks for last answer
"""

import streamlit as st
from langchain_ollama import ChatOllama
from agents import load_retriever, stream_domain_agent, parse_thinking_steps, AVAILABLE_DOMAINS
from graph  import rag_graph

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Multi-Agent RAG", page_icon="🧠", layout="wide")

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700&family=DM+Mono:wght@300;400&display=swap');
html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

section[data-testid="stSidebar"] {
    background: #080810;
    border-right: 1px solid #1a1a2e;
}
section[data-testid="stSidebar"] * { color: #c8c8d8 !important; }

/* Badges */
.badge {
    display: inline-block; padding: 3px 14px; border-radius: 20px;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; margin: 2px 4px 8px 0;
}
.badge-medical { background:#2a0a0a; color:#f87171; border:1px solid #f87171; }
.badge-legal   { background:#1a0a2a; color:#c084fc; border:1px solid #c084fc; }
.badge-tax     { background:#0a2a1a; color:#4ade80; border:1px solid #4ade80; }

/* Thinking panel (live) */
.think-panel {
    background: #06060f;
    border: 1px solid #1a1a3a;
    border-radius: 10px;
    padding: 14px 16px;
    height: 100%;
    min-height: 120px;
}
.think-header {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6366f1;
    margin-bottom: 12px;
}
.think-step {
    display: flex;
    gap: 10px;
    margin-bottom: 10px;
    align-items: flex-start;
    animation: fadein 0.3s ease;
}
@keyframes fadein { from { opacity:0; transform:translateY(4px); } to { opacity:1; } }
.think-icon  { font-size: 1rem; min-width: 22px; margin-top: 1px; }
.think-phase {
    font-size: 0.6rem; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: #6366f1; margin-bottom: 2px;
}
.think-text  {
    font-family: 'DM Mono', monospace; font-size: 0.72rem;
    color: #6868a8; line-height: 1.6;
}
.think-cursor { color: #6366f1; animation: blink 0.8s infinite; }
@keyframes blink { 0%,100%{opacity:1;} 50%{opacity:0;} }

/* Ref line */
.ref-line {
    font-family: 'DM Mono', monospace; font-size: 0.75rem;
    color: #4a6a4a; margin-top: 8px; padding-top: 6px;
    border-top: 1px solid #1a2a1a;
}

/* Sidebar chunks */
.chunk-card {
    background: #0d0d18; border: 1px solid #1e1e2e; border-radius: 8px;
    padding: 10px 12px; margin-bottom: 8px;
    font-family: 'DM Mono', monospace; font-size: 0.72rem;
    line-height: 1.6; color: #8a8aaa;
}
.chunk-meta {
    font-size: 0.63rem; color: #40405a; margin-bottom: 4px;
    letter-spacing: 0.06em; text-transform: uppercase;
}

div[data-testid="stChatInput"] textarea { font-family: 'Syne', sans-serif; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

DOMAIN_ICONS = {"medical": "🏥", "legal": "⚖️", "tax": "🧾"}


# ── Helpers ────────────────────────────────────────────────────────────────────
def render_badges(domains: list[str]):
    html = "".join(
        f'<span class="badge badge-{d}">{DOMAIN_ICONS.get(d,"")} {d}</span>'
        for d in domains if d
    )
    st.markdown(html, unsafe_allow_html=True)


def render_inline_refs(citations: list[dict]):
    if not citations:
        return
    grouped: dict = {}
    for c in citations:
        key = (c["domain"], c.get("source", "unknown"))
        grouped.setdefault(key, [])
        pg = str(c.get("page", "?"))
        if pg not in grouped[key]:
            grouped[key].append(pg)
    parts = []
    for (domain, source), pages in grouped.items():
        icon = DOMAIN_ICONS.get(domain, "📄")
        parts.append(f"{icon} {domain.capitalize()} · {source} · Page {', '.join(pages)}")
    st.markdown(
        f'<div class="ref-line">📚 {" &nbsp;|&nbsp; ".join(parts)}</div>',
        unsafe_allow_html=True,
    )


def build_steps_html(steps: list[dict], cursor: bool = False) -> str:
    """Render parsed thinking steps as animated HTML cards."""
    html = '<div class="think-panel"><div class="think-header">🧠 Thinking Process</div>'
    for step in steps:
        html += (
            f'<div class="think-step">'
            f'<div class="think-icon">{step["icon"]}</div>'
            f'<div>'
            f'<div class="think-phase">{step["phase"]}</div>'
            f'<div class="think-text">{step["content"]}</div>'
            f'</div></div>'
        )
    if cursor:
        html += '<div class="think-cursor" style="margin-left:4px;font-size:1rem;">▌</div>'
    html += "</div>"
    return html


def show_sidebar_chunks(chunks: list[dict]):
    if not chunks:
        return
    st.sidebar.markdown("### 🗂 Retrieved Chunks")
    for i, c in enumerate(chunks, 1):
        icon    = DOMAIN_ICONS.get(c.get("domain", ""), "📄")
        page    = c.get("page", "?")
        source  = c.get("source", "unknown")
        snippet = c.get("snippet", "")
        st.sidebar.markdown(
            f'<div class="chunk-card">'
            f'<div class="chunk-meta">{icon} chunk {i} · page {page} · {source}</div>'
            f'{snippet}</div>',
            unsafe_allow_html=True,
        )


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Multi-Agent RAG")
    st.markdown("---")
    st.markdown(
        "🏥 **Medical** — Diseases, symptoms, treatments\n\n"
        "⚖️ **Legal** — Laws, contracts, compliance\n\n"
        "🧾 **Tax** — Income tax, GST, deductions"
    )
    st.markdown("---")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown("---")
    last_asst = next(
        (m for m in reversed(st.session_state.messages) if m["role"] == "assistant"),
        None,
    )
    if last_asst:
        show_sidebar_chunks(last_asst.get("chunks", []))


# ── Chat history (no thinking shown — already vanished) ───────────────────────
st.markdown("## Ask your documents")
st.caption("Qwen 2.5 · FAISS MMR · LangGraph · 🧠 Live Thinking")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            domains = msg.get("domain", [])
            if isinstance(domains, str):
                domains = [domains] if domains else []
            render_badges(domains)
            st.markdown(msg["content"])
            render_inline_refs(msg.get("citations", []))
        else:
            st.markdown(msg["content"])


# ── New input ──────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask anything — medical, legal, or tax..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        q_lower  = prompt.lower()
        signals  = [" and ", " also ", "as well as", "both", "additionally"]
        is_multi = sum(1 for s in signals if s in q_lower) >= 2 or q_lower.count("?") >= 2

        # ══════════════════════════════════════════════════════════════════════
        # PATH A — MULTI-DOMAIN (no streaming, graph invoke)
        # Shows spinner while agents run, then renders answer + refs cleanly
        # ══════════════════════════════════════════════════════════════════════
        if is_multi:
            # Live thinking placeholder for multi-domain planner steps
            think_ph = st.empty()
            think_ph.markdown(
                build_steps_html([
                    {"icon": "🔎", "phase": "Planning",  "content": "Decomposing your query into sub-tasks..."},
                    {"icon": "⚡", "phase": "Routing",   "content": "Dispatching to parallel domain agents..."},
                ], cursor=True),
                unsafe_allow_html=True,
            )

            result = rag_graph.invoke({
                "original_query": prompt,
                "is_multi":       False,
                "tasks":          [],
                "agent_results":  [],
                "final_answer":   "",
                "final_thinking": "",
                "citations":      [],
            })

            # Thinking vanishes — clear it
            think_ph.empty()

            agent_results = result.get("agent_results", [])
            citations     = result.get("citations", [])
            final_answer  = result.get("final_answer", "")
            thinking      = result.get("final_thinking", "")
            domains       = list(dict.fromkeys(r["domain"] for r in agent_results))

            render_badges(domains)
            st.markdown(final_answer)
            render_inline_refs(citations)

            chunks = [
                {"domain": r["domain"], "page": s["page"],
                 "source": s["source"], "snippet": s["snippet"]}
                for r in agent_results for s in r.get("sources", [])
            ]

            st.session_state.messages.append({
                "role": "assistant", "content": final_answer,
                "domain": domains, "thinking": thinking,
                "citations": citations, "chunks": chunks,
            })

        # ══════════════════════════════════════════════════════════════════════
        # PATH B — SINGLE DOMAIN (streaming)
        # Two columns: thinking steps (left) | answer (right)
        # Thinking column vanishes, answer re-renders full-width on complete
        # ══════════════════════════════════════════════════════════════════════
        else:
            # Classify domain
            with st.spinner("Routing query..."):
                clf_llm = ChatOllama(
                    model="qwen2.5:7b-instruct",
                    base_url="http://localhost:11434",
                    temperature=0,
                )
                domain = clf_llm.invoke(
                    f"Classify into one of {AVAILABLE_DOMAINS}. One word only.\n"
                    f"Query: {prompt}\nDomain:"
                ).content.strip().lower()
                if domain not in AVAILABLE_DOMAINS:
                    domain = "medical"
                raw_chunks = load_retriever(domain).invoke(prompt)

            render_badges([domain])

            # ── Two-column live layout ─────────────────────────────────────
            live_container = st.empty()   # holds the entire 2-col block while streaming

            thinking_text  = ""
            answer_text    = ""
            sources        = []
            inline_ref_str = ""

            for kind, data in stream_domain_agent(domain, prompt, raw_chunks):

                if kind == "sources":
                    sources = data

                elif kind == "thinking":
                    thinking_text += data
                    steps = parse_thinking_steps(thinking_text)

                    # Rebuild two-column HTML on every thinking token
                    with live_container.container():
                        col_think, col_answer = st.columns([2, 3])
                        with col_think:
                            st.markdown(
                                build_steps_html(steps, cursor=True),
                                unsafe_allow_html=True,
                            )
                        with col_answer:
                            if answer_text:
                                st.markdown(answer_text + "▌")
                            else:
                                st.markdown(
                                    '<p style="color:#333;font-size:0.8rem;margin-top:60px;">'
                                    'Waiting for answer...</p>',
                                    unsafe_allow_html=True,
                                )

                elif kind == "inline_ref":
                    inline_ref_str = data

                else:  # answer token
                    answer_text += data
                    steps = parse_thinking_steps(thinking_text) if thinking_text else []

                    with live_container.container():
                        col_think, col_answer = st.columns([2, 3])
                        with col_think:
                            st.markdown(
                                build_steps_html(steps, cursor=False),
                                unsafe_allow_html=True,
                            )
                        with col_answer:
                            st.markdown(answer_text + "▌")

            # ── Generation complete — clear live layout ────────────────────
            live_container.empty()

            # Render final answer full-width (thinking is gone)
            st.markdown(answer_text)

            # Build citations
            citations = []
            if inline_ref_str:
                parts_ref = inline_ref_str.split(",")
                src_name  = parts_ref[0].strip()
                for p in parts_ref[1:]:
                    pg = p.strip().replace("Page", "").strip()
                    if pg:
                        citations.append({
                            "domain": domain, "page": pg,
                            "source": src_name, "snippet": ""
                        })
            if not citations:
                citations = [
                    {"domain": domain, "page": s["page"],
                     "source": s["source"], "snippet": ""}
                    for s in sources
                ]

            render_inline_refs(citations)

            chunks = [
                {"domain": domain, "page": s["page"],
                 "source": s["source"], "snippet": s["snippet"]}
                for s in sources
            ]

            st.session_state.messages.append({
                "role": "assistant", "content": answer_text,
                "domain": [domain], "thinking": thinking_text,
                "citations": citations, "chunks": chunks,
            })

        st.rerun()