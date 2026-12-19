# DocuCite — RAG Document Assistant

A question-answering application based on **Retrieval-Augmented Generation (RAG)**: the system retrieves relevant passages from a corpus (scientific papers on NLP/information retrieval), then an LLM generates an answer **based exclusively on these passages**, citing its sources (document + page).

## Pipeline

| # | Step | File | Choice |
|---|---|---|---|
| 1 | Loading | `rag/loader.py` | PDF/TXT/MD files from `corpus/` |
| 2 | Parsing, OCR & Preprocessing | `rag/loader.py`, `rag/ocr.py` | PyMuPDF; scanned pages (no text layer) fall back to RapidOCR; Unicode normalization, joining hyphenated words, removal of empty pages |
| 3 | Chunking & Metadata | `rag/chunking.py` | `RecursiveCharacterTextSplitter`, 900 characters / 150 overlap, **page by page** → `source`, `page`, `chunk_index` metadata |
| 4 | Embeddings | `rag/embeddings.py` | `intfloat/multilingual-e5-small` (local, free) |
| 5 | Indexing & Storage | `rag/vectorstore.py` | Persistent ChromaDB, cosine distance |
| 6 | Retrieval | `rag/retriever.py`, `rag/lexical.py`, `rag/reranker.py` | Hybrid: dense (cosine) + BM25 fused with RRF over 20 candidates, then cross-encoder reranking down to top-k. The `MIN_SCORE` gate still uses the dense cosine. Toggle via `HYBRID_ENABLED` / `RERANK_ENABLED` / `OCR_ENABLED` or the sidebar |
| 7 | Context Augmentation | `rag/generator.py` | Prompt with numbered excerpts `[S1]..[Sk]`, strict instructions |
| 8 | Answer Generation | `rag/generator.py`, `rag/pipeline.py` | Groq `llama-3.3-70b-versatile`, source citations |

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for Python dependency and environment management.

### 1. Install uv

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 3. Install project dependencies

```bash
uv sync
```

## Running the Application

Start the Streamlit application:

```bash
uv run streamlit run app.py
```