
import os
import pdfplumber
from dotenv import load_dotenv
from supabase import create_client
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.documents import Document

load_dotenv()

supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_SERVICE_KEY"]
)

embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# ── Ingest one PDF ─────────────────────────────────────────────────────────────
def ingest_pdf(pdf_path: str, source_label: str):
    """Extract → chunk → embed → store one PDF."""
    raw_pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                raw_pages.append((i + 1, text))

    docs = []
    for page_num, text in raw_pages:
        chunks = splitter.split_text(text)
        for idx, chunk in enumerate(chunks):
            docs.append(Document(
                page_content=chunk,
                metadata={
                    "source":      source_label,   # "finance" | "legal" | "medical"
                    "page":        page_num,
                    "chunk_index": idx
                }
            ))

    SupabaseVectorStore.from_documents(
        docs,
        embeddings,
        client=supabase,
        table_name="documents",
        query_name="match_documents"
    )
    print(f"Ingested {len(docs):4d} chunks  ←  {source_label}  ({pdf_path})")

if __name__ == "__main__":
    ingest_pdf("pdfs/finance.pdf", "finance")
    ingest_pdf("pdfs/legal.pdf",   "legal")
    ingest_pdf("pdfs/medical.pdf", "medical")