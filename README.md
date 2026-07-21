# 📄 Personal Document Q&A

A beginner-friendly RAG app built with LangChain + ChromaDB + Streamlit.
Ask questions about any PDF and get grounded answers with source citations.

---

## How it works

```
PDFs → Load → Split into chunks → Embed (OpenAI) → Store (Chroma)
                                                         ↓
                               Answer ← LLM (GPT-4o-mini) ← Retrieve top-K chunks
```

| Step | What happens | LangChain class |
|------|-------------|-----------------|
| Load | Read PDF pages | `PyPDFLoader` |
| Split | Break pages into overlapping chunks | `RecursiveCharacterTextSplitter` |
| Embed | Turn text into vectors | `OpenAIEmbeddings` |
| Store | Save vectors to disk | `Chroma` |
| Retrieve | Find most similar chunks for a query | `vectorstore.as_retriever()` |
| Generate | LLM answers using only retrieved chunks | `RetrievalQA` + custom prompt |

---

## Setup

### 1. Clone & install

```bash
git clone <your-repo>
cd rag-qa
pip install -r requirements.txt
```

### 2. Add your OpenAI key

```bash
cp .env.example .env
# Edit .env and paste your key: OPENAI_API_KEY=sk-...
```

### 3. Add PDFs

Drop any `.pdf` files into the `docs/` folder.

### 4. Build the index (one-time)

```bash
python app/rag_pipeline.py ingest
```

### 5. Ask questions via CLI

```bash
python app/rag_pipeline.py "What is the main argument of this paper?"
```

### 6. Or run the Streamlit UI

```bash
streamlit run app/ui.py
```

Then open http://localhost:8501 in your browser.
Upload PDFs in the sidebar, click **Build Index**, then start chatting.

---

## Project structure

```
rag-qa/
├── app/
│   ├── rag_pipeline.py   # Core RAG logic (load → split → embed → retrieve → generate)
│   └── ui.py             # Streamlit chat UI
├── docs/                 # Put your PDFs here
├── chroma_db/            # Auto-created: persisted vector store
├── requirements.txt
└── .env.example
```

---

## Things to try next

- **Swap the LLM** — replace `gpt-4o-mini` with `claude-3-haiku` or a local Ollama model
- **Try MMR retrieval** — change `search_type="similarity"` to `"mmr"` for more diverse chunks
- **Add metadata filtering** — filter by filename so you can query a specific document
- **Support more file types** — add `TextLoader`, `CSVLoader`, or `WebBaseLoader`
- **Experiment with chunk size** — smaller chunks = more precise retrieval; larger = more context
