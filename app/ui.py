"""
ui.py — Streamlit chat interface for the RAG Q&A app
------------------------------------------------------
Run with:  streamlit run app/ui.py
"""

import os
import streamlit as st
from pathlib import Path
from rag_pipeline import ingest, load_vectorstore, build_qa_chain, ask

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="centered",
)

st.title("📄 Document Q&A")
st.caption("Upload PDFs, then ask questions about them.")

# ── Sidebar: upload & ingest ──────────────────────────────────────────────────

with st.sidebar:
    st.header("1 · Add Documents")

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        docs_dir = Path("./docs")
        docs_dir.mkdir(exist_ok=True)

        for f in uploaded_files:
            dest = docs_dir / f.name
            dest.write_bytes(f.read())

        st.success(f"{len(uploaded_files)} file(s) saved to ./docs")

    st.divider()
    st.header("2 · Index Documents")

    if st.button("⚡ Build Index", use_container_width=True):
        with st.spinner("Embedding documents… this may take a minute."):
            try:
                ingest()
                st.session_state["indexed"] = True
                st.success("Index built! Start asking questions.")
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    # Show index status
    chroma_exists = Path("./chroma_db").exists()
    if chroma_exists or st.session_state.get("indexed"):
        st.info("✅ Index ready")
    else:
        st.warning("No index yet — upload PDFs and click Build Index.")

# ── Load QA chain (cached so it's only built once per session) ────────────────

@st.cache_resource
def get_chain():
    vs = load_vectorstore()
    return build_qa_chain(vs)

# ── Chat interface ────────────────────────────────────────────────────────────

# Store conversation in session state
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Render previous messages
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    file = Path(src.metadata.get("source", "unknown")).name
                    page = src.metadata.get("page", "?")
                    st.markdown(f"**{file}** — page {page}")
                    st.caption(src.page_content[:300] + "…")

# Chat input
if question := st.chat_input("Ask a question about your documents…"):

    # Check index exists
    if not Path("./chroma_db").exists() and not st.session_state.get("indexed"):
        st.warning("Please build the index first (sidebar → Build Index).")
        st.stop()

    # Show user message
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching documents…"):
            try:
                chain = get_chain()
                result = ask(chain, question)
                answer  = result["answer"]
                sources = result["sources"]
            except Exception as e:
                answer  = f"Error: {e}"
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("Sources"):
                for src in sources:
                    file = Path(src.metadata.get("source", "unknown")).name
                    page = src.metadata.get("page", "?")
                    st.markdown(f"**{file}** — page {page}")
                    st.caption(src.page_content[:300] + "…")

    # Save to history
    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
