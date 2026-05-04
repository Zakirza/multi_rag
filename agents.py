"""
agents.py
---------
FAISS loaders, RAG chain builder, and domain agents.
Each agent returns BOTH the answer AND source documents (with page refs).
"""

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
import os

import re as _re

# ── Thinking phase parser ──────────────────────────────────────────────────────
_PHASES = [
    (["let me", "i will", "i need to", "first", "start", "begin", "look at"],
     "Getting Started", "🔎"),
    (["context", "document", "provided", "reading", "given", "passage", "text"],
     "Reading Context", "📖"),
    (["question", "asking", "wants", "query", "understand", "user", "looking for"],
     "Understanding Question", "🎯"),
    (["page", "source", "found", "states", "mentions", "according", "evidence", "says"],
     "Finding Evidence", "🔍"),
    (["however", "but", "although", "contradict", "unclear", "not found", "missing", "no mention"],
     "Checking Gaps", "⚠️"),
    (["therefore", "conclude", "answer is", "so the", "thus", "final", "based on", "summarize"],
     "Forming Answer", "💡"),
    (["also", "additionally", "should mention", "worth noting", "important", "note that"],
     "Adding Detail", "📝"),
]

def parse_thinking_steps(thinking_text: str) -> list[dict]:
    """
    Splits raw <think> text into labeled process steps.
    Returns: [{phase, icon, content}]
    """
    if not thinking_text.strip():
        return [{"phase": "Analyzing", "icon": "🧠", "content": thinking_text}]

    sentences = _re.split(r'(?<=[.!?\n])\s+', thinking_text.strip())
    steps     = []
    cur_phase = "Analyzing"
    cur_icon  = "🧠"
    cur_lines = []

    for sentence in sentences:
        s_low = sentence.lower()
        matched_phase, matched_icon = None, None
        for keywords, phase, icon in _PHASES:
            if any(kw in s_low for kw in keywords):
                matched_phase, matched_icon = phase, icon
                break

        if matched_phase and matched_phase != cur_phase:
            if cur_lines:
                steps.append({"phase": cur_phase, "icon": cur_icon,
                               "content": " ".join(cur_lines).strip()})
            cur_phase, cur_icon, cur_lines = matched_phase, matched_icon, [sentence]
        else:
            cur_lines.append(sentence)

    if cur_lines:
        steps.append({"phase": cur_phase, "icon": cur_icon,
                       "content": " ".join(cur_lines).strip()})
    return steps if steps else [{"phase": "Analyzing", "icon": "🧠", "content": thinking_text}]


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