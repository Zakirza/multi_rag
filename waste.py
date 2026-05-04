"""
app.py
------
Streamlit UI — Multi-domain RAG.
- Chat area: domain badge + thinking expander + answer + inline reference line
- Sidebar: retrieved chunks with page numbers for the last answer
"""

import streamlit as st
from langchain_ollama import ChatOllama
from agents import load_retriever, stream_domain_agent, AVAILABLE_DOMAINS
from graph  import rag_graph

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent RAG",
    page_icon="🧠",
    layout="wide",
)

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

.badge {
    display: inline-block;
    padding: 3px 14px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin: 2px 4px 8px 0;
}
.badge-medical { background: #2a0a0a; color: #f87171; border: 1px solid #f87171; }
.badge-legal   { background: #1a0a2a; color: #c084fc; border: 1px solid #c084fc; }
.badge-tax     { background: #0a2a1a; color: #4ade80; border: 1px solid #4ade80; }

.thinking-box {
    background: #080812;
    border: 1px solid #1e1e3a;
    border-left: 3px solid #6366f1;
    border-radius: 8px;
    padding: 12px 16px;
    font-family: 'DM Mono', monospace;
    font-size: 0.76rem;
    line-height: 1.8;
    color: #6060a0;
    white-space: pre-wrap;
    margin-bottom: 10px;
}

.ref-line {
    font-family: 'DM Mono', monospace;
    font-size: 0.76rem;
    color: #4a6a4a;
    margin-top: 8px;
    padding-top: 6px;
    border-top: 1px solid #1a2a1a;
}

.chunk-card {
    background: #0d0d18;
    border: 1px solid #1e1e2e;
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 8px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    line-height: 1.6;
    color: #8a8aaa;
}
.chunk-meta {
    font-size: 0.63rem;
    color: #40405a;
    margin-bottom: 4px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

div[data-testid="stChatInput"] textarea { font-family: 'Syne', sans-serif; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Each msg: {role, content, domain, thinking, citations, chunks}

DOMAIN_ICONS = {"medical": "🏥", "legal": "⚖️", "tax": "🧾"}


# ── Helpers ────────────────────────────────────────────────────────────────────
def render_badges(domains: list[str]):
    html = "".join(
        f'<span class="badge badge-{d}">{DOMAIN_ICONS.get(d,"")} {d}</span>'
        for d in domains if d
    )
    st.markdown(html, unsafe_allow_html=True)


def render_inline_refs(citations: list[dict]):
    """Single compact line below the answer: 📚 Medical · file.pdf · Page 3, 7"""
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

    line = " &nbsp;|&nbsp; ".join(parts)
    st.markdown(f'<div class="ref-line">📚 {line}</div>', unsafe_allow_html=True)


def show_sidebar_chunks(chunks: list[dict]):
    """Render retrieved chunks in sidebar."""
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
            f'<div class="chunk-meta">{icon} chunk {i} &nbsp;·&nbsp; page {page} &nbsp;·&nbsp; {source}</div>'
            f'{snippet}'
            f'</div>',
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

    # Chunks from last assistant message
    last_asst = next(
        (m for m in reversed(st.session_state.messages) if m["role"] == "assistant"),
        None,
    )
    if last_asst:
        show_sidebar_chunks(last_asst.get("chunks", []))


# ── Main area ──────────────────────────────────────────────────────────────────
st.markdown("## Ask your documents")
st.caption("Qwen 2.5 · FAISS MMR · LangGraph · 🧠 Thinking")

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            domains = msg.get("domain", [])
            if isinstance(domains, str):
                domains = [domains] if domains else []
            render_badges(domains)

            if msg.get("thinking"):
                with st.expander("🧠 Thinking", expanded=False):
                    st.markdown(
                        f'<div class="thinking-box">{msg["thinking"]}</div>',
                        unsafe_allow_html=True,
                    )

            st.markdown(msg["content"])
            render_inline_refs(msg.get("citations", []))
        else:
            st.markdown(msg["content"])


# ── Handle input ───────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask anything — medical, legal, or tax..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        q_lower  = prompt.lower()
        signals  = [" and ", " also ", "as well as", "both", "additionally"]
        is_multi = sum(1 for s in signals if s in q_lower) >= 2 or q_lower.count("?") >= 2

        # ── PATH A: multi-domain ───────────────────────────────────────────────
        if is_multi:
            with st.spinner("Routing to agents..."):
                result = rag_graph.invoke({
                    "original_query": prompt,
                    "is_multi":       False,
                    "tasks":          [],
                    "agent_results":  [],
                    "final_answer":   "",
                    "final_thinking": "",
                    "citations":      [],
                })

            agent_results = result.get("agent_results", [])
            citations     = result.get("citations", [])
            final_answer  = result.get("final_answer", "")
            thinking      = result.get("final_thinking", "")
            domains       = list(dict.fromkeys(r["domain"] for r in agent_results))

            render_badges(domains)

            if thinking:
                with st.expander("🧠 Thinking", expanded=False):
                    st.markdown(
                        f'<div class="thinking-box">{thinking}</div>',
                        unsafe_allow_html=True,
                    )

            st.markdown(final_answer)
            render_inline_refs(citations)

            # Build chunks for sidebar
            chunks = [
                {"domain": r["domain"], "page": s["page"], "source": s["source"], "snippet": s["snippet"]}
                for r in agent_results
                for s in r.get("sources", [])
            ]

            st.session_state.messages.append({
                "role":      "assistant",
                "content":   final_answer,
                "domain":    domains,
                "thinking":  thinking,
                "citations": citations,
                "chunks":    chunks,
            })

        # ── PATH B: single-domain streaming ───────────────────────────────────
        else:
            with st.spinner("Routing query..."):
                clf_llm = ChatOllama(
                    model="qwen2.5:7b-instruct",
                    base_url="http://localhost:11434",
                    temperature=0,
                )
                domain = clf_llm.invoke(
                    f"Classify into one of {AVAILABLE_DOMAINS}. One word only.\nQuery: {prompt}\nDomain:"
                ).content.strip().lower()
                if domain not in AVAILABLE_DOMAINS:
                    domain = "medical"
                raw_chunks = load_retriever(domain).invoke(prompt)

            render_badges([domain])

            answer_placeholder = st.empty()
            thinking_text      = ""
            answer_text        = ""
            sources            = []
            inline_ref_str     = ""

            with st.expander("🧠 Thinking", expanded=True):
                thinking_placeholder = st.empty()

            for kind, data in stream_domain_agent(domain, prompt, raw_chunks):
                if kind == "sources":
                    sources = data
                elif kind == "thinking":
                    thinking_text += data
                    thinking_placeholder.markdown(
                        f'<div class="thinking-box">{thinking_text}▌</div>',
                        unsafe_allow_html=True,
                    )
                elif kind == "inline_ref":
                    inline_ref_str = data
                else:
                    answer_text += data
                    answer_placeholder.markdown(answer_text + "▌")

            thinking_placeholder.markdown(
                f'<div class="thinking-box">{thinking_text}</div>',
                unsafe_allow_html=True,
            )
            answer_placeholder.markdown(answer_text)

            # Citations
            citations = []
            if inline_ref_str:
                parts_ref = inline_ref_str.split(",")
                src_name  = parts_ref[0].strip()
                for p in parts_ref[1:]:
                    pg = p.strip().replace("Page", "").strip()
                    if pg:
                        citations.append({"domain": domain, "page": pg, "source": src_name, "snippet": ""})
            if not citations:
                citations = [
                    {"domain": domain, "page": s["page"], "source": s["source"], "snippet": ""}
                    for s in sources
                ]

            render_inline_refs(citations)

            chunks = [
                {"domain": domain, "page": s["page"], "source": s["source"], "snippet": s["snippet"]}
                for s in sources
            ]

            st.session_state.messages.append({
                "role":      "assistant",
                "content":   answer_text,
                "domain":    [domain],
                "thinking":  thinking_text,
                "citations": citations,
                "chunks":    chunks,
            })

        st.rerun()



from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
import os

# ── Config ─────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "mxbai-embed-large"
LLM_MODEL       = "qwen2.5:7b-instruct"
OLLAMA_BASE_URL = "http://localhost:11434"
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
INDEX_BASE      = os.path.join(BASE_DIR, "faiss_indexes")

# ── MMR config ─────────────────────────────────────────────────────────────────
MMR_K           = 4     # final chunks returned
MMR_FETCH_K     = 20    # candidate pool
MMR_LAMBDA      = 0.7   # 1.0 = max relevance | 0.0 = max diversity

# ── RAG Prompt ─────────────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate.from_template("""
You are a specialized {domain} expert assistant.

Before answering, show your reasoning inside <think>...</think> tags.
Then provide your final answer after </think>.

Rules:
- Use ONLY the context provided below to answer the question.
- Each context chunk is labeled [Source: <filename> | Page <n>].
- After your answer, on a NEW LINE write ONLY:
  References: <filename>, Page <pages>
  where <pages> is a comma-separated list of the page numbers you actually used.
  Example:  References: diabetes_guide.pdf, Page 3, 7, 12
- Do NOT add any other text after the References line.
- If the answer is not found in the context, say "I could not find relevant information in the {domain} document." and omit the References line.

Context:
{context}

Question: {question}

<think>
Let me analyze the context carefully...
</think>

Answer:
""")


# ── Shared helpers ─────────────────────────────────────────────────────────────
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)


def get_llm(streaming: bool = True) -> ChatOllama:
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        streaming=streaming,
        temperature=0.2,
    )


def load_retriever(domain: str):
    """Load FAISS index for a domain and return an MMR retriever."""
    index_path = os.path.join(INDEX_BASE, f"{domain}_index")

    if not os.path.exists(os.path.join(index_path, "index.faiss")):
        raise FileNotFoundError(
            f"FAISS index not found for domain '{domain}' at: {index_path}\n"
            "Run your ingestion script first to build the index."
        )

    db = FAISS.load_local(
        index_path,
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
    retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": MMR_K, "fetch_k": MMR_FETCH_K, "lambda_mult": MMR_LAMBDA},
    )
    print(f"  → [{domain}] MMR retriever loaded (k={MMR_K}, fetch_k={MMR_FETCH_K}, λ={MMR_LAMBDA})")
    return retriever


def format_docs(docs: list[Document]) -> str:
    """Format docs into context string with page references."""
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')} | Page {doc.metadata.get('page', '?')}]:\n{doc.page_content}"
        for doc in docs
    )


def extract_sources(docs: list[Document]) -> list[dict]:
    """
    Extract structured source metadata from retrieved documents.
    Returns list of {page, source, snippet} for citation display.
    """
    sources = []
    for doc in docs:
        sources.append({
            "page":    doc.metadata.get("page", "?"),
            "source":  doc.metadata.get("source", "unknown"),
            "snippet": doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""),
        })
    return sources


# ── Core agent runner (used by graph nodes) ────────────────────────────────────
def run_domain_agent(domain: str, query: str) -> dict:
    """
    Runs RAG for a single domain query.
    Returns: {domain, query, answer, sources, thinking}
    """
    try:
        retriever = load_retriever(domain)
        docs      = retriever.invoke(query)
        context   = format_docs(docs)
        sources   = extract_sources(docs)

        llm = get_llm(streaming=False)

        prompt_value = RAG_PROMPT.format(
            domain=domain,
            context=context,
            question=query,
        )
        result = llm.invoke(prompt_value)
        full_text = result.content if hasattr(result, "content") else str(result)

        # Split thinking vs answer
        thinking = ""
        answer   = full_text
        if "<think>" in full_text and "</think>" in full_text:
            think_start = full_text.find("<think>") + len("<think>")
            think_end   = full_text.find("</think>")
            thinking    = full_text[think_start:think_end].strip()
            answer      = full_text[think_end + len("</think>"):].strip()
            if answer.startswith("Answer:"):
                answer = answer[len("Answer:"):].strip()

        # Parse "References: filename.pdf, Page 3, 7" out of answer body
        inline_ref  = ""
        clean_lines = []
        for line in answer.splitlines():
            if line.strip().lower().startswith("references:"):
                inline_ref = line.strip()[len("references:"):].strip()
            else:
                clean_lines.append(line)
        answer = "\n".join(clean_lines).strip()

        return {
            "domain":     domain,
            "query":      query,
            "answer":     answer,
            "inline_ref": inline_ref,
            "thinking":   thinking,
            "sources":    sources,
            "status":     "success",
        }

    except Exception as e:
        return {
            "domain":     domain,
            "query":      query,
            "answer":     f"[{domain} agent error: {str(e)}]",
            "inline_ref": "",
            "thinking":   "",
            "sources":    [],
            "status":     "error",
        }


# ── Streaming variant (for single-domain fast path in app.py) ─────────────────
def stream_domain_agent(domain: str, query: str, chunks: list):
    """
    Streams LLM response for a single domain.
    Yields: ("thinking", token) | ("answer", token) | ("sources", sources_list)
    """
    context = format_docs(chunks)
    sources = extract_sources(chunks)

    # Yield sources immediately so UI can render chunk cards
    yield ("sources", sources)

    from langchain_core.messages import HumanMessage, SystemMessage

    system_prompt = f"""You are a specialized {domain} expert assistant.
Use ONLY the context provided to answer the question.
Think step by step inside <think>...</think> tags before giving your final answer.
After </think>, give a clear answer.
Each context chunk is labeled [Source: <filename> | Page <n>].
At the very end of your answer (on its own line) write:
References: <filename>, Page <pages>
where <pages> are the page numbers you used, comma-separated.
Example: References: diabetes_guide.pdf, Page 3, 7
If the answer is not in the context, say so and omit the References line."""

    user_prompt = f"""Context:
{context}

Question: {query}

Answer:"""

    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
        streaming=True,
    )

    in_thinking  = False
    buffer       = ""
    answer_buf   = ""   # accumulates full answer to parse References at the end

    for chunk in llm.stream([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]):
        token  = chunk.content
        buffer += token

        if "<think>" in buffer:
            in_thinking = True
            buffer = buffer.replace("<think>", "")

        if "</think>" in buffer:
            parts = buffer.split("</think>", 1)
            if parts[0]:
                yield ("thinking", parts[0])
            in_thinking = False
            buffer = parts[1] if len(parts) > 1 else ""
            if buffer:
                answer_buf += buffer
                yield ("answer", buffer)
                buffer = ""
            continue

        if in_thinking:
            yield ("thinking", token)
            buffer = ""
        else:
            answer_buf += token
            yield ("answer", token)
            buffer = ""

    # After full stream: extract and yield the References line separately
    inline_ref  = ""
    clean_lines = []
    for line in answer_buf.splitlines():
        if line.strip().lower().startswith("references:"):
            inline_ref = line.strip()[len("references:"):].strip()
        else:
            clean_lines.append(line)
    if inline_ref:
        yield ("inline_ref", inline_ref)


# ── Agent registry (kept for backward compat) ──────────────────────────────────
AGENT_REGISTRY = {
    "medical": lambda q: stream_domain_agent("medical", q, load_retriever("medical").invoke(q)),
    "legal":   lambda q: stream_domain_agent("legal",   q, load_retriever("legal").invoke(q)),
    "tax":     lambda q: stream_domain_agent("tax",     q, load_retriever("tax").invoke(q)),
}

AVAILABLE_DOMAINS = list(AGENT_REGISTRY.keys())


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = run_domain_agent("medical", "What are the key points in this document?")
    print(f"Domain  : {result['domain']}")
    print(f"Status  : {result['status']}")
    print(f"Answer  : {result['answer'][:200]}")
    print(f"Sources : {result['sources']}")