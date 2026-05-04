"""
ingest.py
---------
Loads each PDF, splits into chunks, creates embeddings using
Ollama's mxbai-embed-large model, builds a FAISS HNSW index,
and saves a separate index for each document (medical / legal / tax).
"""

import os
import numpy as np
import faiss
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

# ── Paths ──────────────────────────────────────────────────────────────────────
PDF_PATHS = {
    "medical": "pdfs/medical.pdf",
    "legal":   "pdfs/legal.pdf",
    "tax":     "pdfs/tax.pdf",
}

INDEX_BASE = "faiss_indexes"

# ── Models ─────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "mxbai-embed-large"
OLLAMA_BASE_URL = "http://localhost:11434"

# ── Chunking ───────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50

# ── HNSW config ────────────────────────────────────────────────────────────────
EMBEDDING_DIM   = 1024   # mxbai-embed-large output dimension
HNSW_M          = 32     # number of connections per node (higher = better accuracy, more memory)
HNSW_EF_CONSTR  = 200    # build quality (higher = better index, slower build)
HNSW_EF_SEARCH  = 50     # search quality (higher = more accurate, slower search)


def get_embeddings() -> OllamaEmbeddings:
    """Load Ollama mxbai-embed-large embedding model."""
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


def load_and_split(pdf_path: str) -> list:
    """Load PDF and split into overlapping text chunks."""
    loader    = PyMuPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"  → {pdf_path}: {len(documents)} pages  |  {len(chunks)} chunks")
    return chunks


def build_hnsw_index() -> faiss.IndexHNSWFlat:
    """
    Create a FAISS HNSW index.

    HNSW (Hierarchical Navigable Small World):
    - Graph-based approximate nearest neighbor search
    - Much faster than brute-force flat index at scale
    - M=32       : connections per node (accuracy vs memory)
    - efConstruction=200 : build quality
    - efSearch=50        : query-time accuracy
    """
    index = faiss.IndexHNSWFlat(EMBEDDING_DIM, HNSW_M)
    index.hnsw.efConstruction = HNSW_EF_CONSTR
    index.hnsw.efSearch       = HNSW_EF_SEARCH
    print(f"  → HNSW index created (dim={EMBEDDING_DIM}, M={HNSW_M}, efConstruction={HNSW_EF_CONSTR}, efSearch={HNSW_EF_SEARCH})")
    return index


def build_faiss_index(chunks: list, embeddings: OllamaEmbeddings, save_path: str):
    """
    Embed chunks, insert into HNSW index, and persist to disk.
    """
    os.makedirs(save_path, exist_ok=True)

    print(f"  → Embedding {len(chunks)} chunks with mxbai-embed-large ...")

    # Step 1: Get raw embeddings as numpy array
    texts      = [chunk.page_content for chunk in chunks]
    vectors    = embeddings.embed_documents(texts)
    vectors_np = np.array(vectors, dtype=np.float32)

    # Step 2: Build HNSW index and add vectors
    hnsw_index = build_hnsw_index()
    hnsw_index.add(vectors_np)
    print(f"  → Added {hnsw_index.ntotal} vectors to HNSW index")

    # Step 3: Wrap into LangChain FAISS vectorstore
    db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )
    # Replace internal index with our HNSW index
    db.index = hnsw_index

    # Step 4: Save to disk
    db.save_local(save_path)
    print(f"  → Saved HNSW FAISS index to: {save_path}/")


def ingest_all():
    """
    Main pipeline:
    For each PDF → load → split → embed → HNSW index → save
    """
    print("=" * 55)
    print(" Multi-PDF Ingestion Pipeline")
    print(" Embedding  : mxbai-embed-large (Ollama)")
    print(" Index Type : FAISS + HNSW (IndexHNSWFlat)")
    print("=" * 55)

    embeddings = get_embeddings()

    for domain, pdf_path in PDF_PATHS.items():
        print(f"\n[{domain.upper()}]")

        if not os.path.exists(pdf_path):
            print(f"  ⚠  File not found: {pdf_path} — skipping.")
            continue

        chunks     = load_and_split(pdf_path)
        index_path = os.path.join(INDEX_BASE, f"{domain}_index")
        build_faiss_index(chunks, embeddings, index_path)

    print("\n" + "=" * 55)
    print("✅  Ingestion complete!")
    print(f"\nIndexes stored in: {INDEX_BASE}/")
    print("    ├── medical_index/   (HNSW · index.faiss + index.pkl)")
    print("    ├── legal_index/     (HNSW · index.faiss + index.pkl)")
    print("    └── tax_index/       (HNSW · index.faiss + index.pkl)")
    print("=" * 55)


if __name__ == "__main__":
    ingest_all()