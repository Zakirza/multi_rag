import os
from typing import Generator, Literal
from dotenv import load_dotenv
from supabase import create_client
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel

load_dotenv()

# ── Clients ────────────────────────────────────────────────────────────────────
supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_SERVICE_KEY"]
)

# Embedding model — must match the 384-dim column in Supabase
_embedder = SentenceTransformer("all-MiniLM-L6-v2")

def embed(text: str) -> list[float]:
    return _embedder.encode(text, normalize_embeddings=True).tolist()

def retrieve(query: str, domain: str, k: int = 5) -> list[Document]:
    """
    Call the match_documents RPC directly — bypasses LangChain's
    SupabaseVectorStore to avoid the supabase-py v2 incompatibility.
    Returns a list of LangChain Document objects.
    """
    result = supabase.rpc(
        "match_documents",
        {
            "query_embedding": embed(query),
            "filter":          {"source": domain},
        }
    ).execute()

    docs = []
    for row in (result.data or [])[:k]:
        docs.append(Document(
            page_content=row["content"],
            metadata=row["metadata"],
        ))
    return docs

# ── 1. Router: LLM classifies query into a domain ─────────────────────────────
class RouteQuery(BaseModel):
    destination: Literal["finance", "legal", "medical"]

# Use a small, fast model just for routing (no streaming needed)
router_llm = ChatOllama(model="qwen2.5:7b-instruct", temperature=0)
structured_router = router_llm.with_structured_output(RouteQuery)

router_prompt = ChatPromptTemplate.from_template("""
You are a query routing agent. Classify the user query into exactly one category.

Categories:
  finance  → tax, income, revenue, budget, investments, accounts, money, GST, financial
  legal    → contracts, laws, IPC, sections, rights, clauses, penalties, court, offences
  medical  → health, body, diseases, symptoms, treatments, diabetes, medicine, nutrition

Respond only with the category name.

User Query: {query}
""")

router_chain = router_prompt | structured_router

# ── 2. Answer: streaming LLM grounded in retrieved context ────────────────────
answer_llm = ChatOllama(
    model="qwen2.5:7b-instruct",
    temperature=0.1,
    streaming=True
)

answer_prompt = ChatPromptTemplate.from_template("""
You are an expert assistant for {domain} documents.
Answer the question strictly based on the context below.
If the answer is not in the context, say "I don't have that information in the provided document."
Always mention the page number when referencing a specific fact.

Context:
{context}

Question: {query}

Answer:
""")

answer_chain = answer_prompt | answer_llm | StrOutputParser()

# ── 3. Public API ──────────────────────────────────────────────────────────────
def ask(query: str) -> Generator[str, None, None]:
    """
    Classify query → retrieve chunks → stream answer tokens.
    Yields:  tokens  (str)  consumed by st.write_stream()
    Also stores route + chunks in a module-level variable so
    the Streamlit UI can display them after streaming completes.
    """
    # Step 1: classify
    route = router_chain.invoke({"query": query})
    ask.last_domain = route.destination           # expose for UI

    # Step 2: retrieve top-5 chunks filtered by domain (direct RPC — avoids supabase-py v2 bug)
    chunks = retrieve(query, domain=route.destination, k=5)
    ask.last_chunks = chunks                      # expose for UI

    # Build context string
    context = "\n\n---\n\n".join(
        f"[Page {c.metadata.get('page', '?')}] {c.page_content}"
        for c in chunks
    )

    # Step 3: stream answer
    yield from answer_chain.stream({
        "domain":  route.destination,
        "context": context,
        "query":   query,
    })

# Initialise module-level state
ask.last_domain = None
ask.last_chunks = []