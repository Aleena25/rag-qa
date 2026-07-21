"""
rag_pipeline.py — Core RAG logic
---------------------------------
Covers the full pipeline:
  1. Load PDF documents
  2. Split into chunks
  3. Embed & store in a vector DB (Chroma)
  4. Retrieve relevant chunks for a query
  5. Generate an answer with source citations
"""

import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

# ── Constants ────────────────────────────────────────────────────────────────

CHROMA_DIR = "./chroma_db"       # Where vectors are persisted
DOCS_DIR   = "./docs"            # Drop your PDFs here
CHUNK_SIZE = 1000                # Characters per chunk
CHUNK_OVERLAP = 200              # Overlap between chunks (helps context continuity)
TOP_K = 4                        # How many chunks to retrieve per query

# ── Prompt ───────────────────────────────────────────────────────────────────

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant. Answer the question using ONLY the
context below. If the answer isn't in the context, say "I don't have enough
information to answer that."

Context:
{context}

Question: {question}

Answer:""",
)

# ── Step 1: Load Documents ───────────────────────────────────────────────────

def load_documents(docs_dir: str = DOCS_DIR) -> list:
    """Load all PDFs from a directory. Each page becomes a Document."""
    loader = DirectoryLoader(
        docs_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    documents = loader.load()
    print(f"[load] Loaded {len(documents)} pages from {docs_dir}")
    return documents


# ── Step 2: Split into Chunks ────────────────────────────────────────────────

def split_documents(documents: list) -> list:
    """
    Split long pages into smaller overlapping chunks.
    RecursiveCharacterTextSplitter tries to split on paragraphs → sentences → words
    so chunks stay semantically coherent.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"[split] {len(documents)} pages → {len(chunks)} chunks")
    return chunks


# ── Step 3: Embed & Store ────────────────────────────────────────────────────

def build_vectorstore(chunks: list, persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Embed each chunk with OpenAI's text-embedding-3-small and store in Chroma.
    The DB is persisted to disk so you only need to do this once per document set.
    """
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
    )
    print(f"[embed] Stored {len(chunks)} chunks in Chroma at '{persist_dir}'")
    return vectorstore


def load_vectorstore(persist_dir: str = CHROMA_DIR) -> Chroma:
    """Load an existing Chroma DB from disk (no re-embedding needed)."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    print(f"[load] Loaded existing vectorstore from '{persist_dir}'")
    return vectorstore


# ── Step 4+5: Retrieve & Generate ───────────────────────────────────────────

def build_qa_chain(vectorstore: Chroma) -> RetrievalQA:
    """
    Wire together:
      - A retriever (fetches TOP_K most similar chunks)
      - An LLM (GPT-4o-mini — fast & cheap for dev)
      - A custom prompt that grounds answers in retrieved context
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    retriever = vectorstore.as_retriever(
        search_type="similarity",   # Try "mmr" for more diverse results
        search_kwargs={"k": TOP_K},
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",         # "stuff" = paste all chunks into one prompt
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    return qa_chain


def ask(qa_chain: RetrievalQA, question: str) -> dict:
    """
    Run a question through the chain.
    Returns {"answer": str, "sources": [Document, ...]}
    """
    result = qa_chain.invoke({"query": question})
    return {
        "answer": result["result"],
        "sources": result["source_documents"],
    }


# ── Convenience: ingest pipeline ─────────────────────────────────────────────

def ingest(docs_dir: str = DOCS_DIR, persist_dir: str = CHROMA_DIR) -> Chroma:
    """Full ingest: load → split → embed → persist. Run once per document set."""
    docs   = load_documents(docs_dir)
    chunks = split_documents(docs)
    return build_vectorstore(chunks, persist_dir)


# ── Quick CLI test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # Usage: python rag_pipeline.py ingest
    #        python rag_pipeline.py "What is the main topic of the document?"

    if len(sys.argv) < 2:
        print("Usage:\n  python rag_pipeline.py ingest\n  python rag_pipeline.py '<question>'")
        sys.exit(1)

    if sys.argv[1] == "ingest":
        ingest()
    else:
        question = sys.argv[1]
        vs = load_vectorstore()
        chain = build_qa_chain(vs)
        out = ask(chain, question)
        print(f"\nAnswer: {out['answer']}\n")
        print("Sources:")
        for doc in out["sources"]:
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            print(f"  - {src}, page {page}")
