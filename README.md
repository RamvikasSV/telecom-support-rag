# Telecom Support RAG Chatbot

**Live Demo:** [https://telecom-support-rag.vercel.app](https://telecom-support-rag.vercel.app)

A Retrieval-Augmented Generation (RAG) customer care chatbot for telecom support. It answers questions about mobile connectivity, billing, SIM issues, and roaming by retrieving relevant context from three knowledge sources and streaming responses with **Qwen3.8-27B** via **Groq**.

## Features

- **3-Source Merged RAG Retrieval**: Searches across official FAQs (`data/faq.csv`), resolved support tickets (`data/tickets.db`), and the Telecom Technical Reference Guide (`data/telecom_guide.pdf`), merging the top-3 matches from each collection (up to 9 context chunks per query).
- **Real-Time Streaming UI**: FastAPI + Server-Sent Events (SSE) backend with an interactive dark-themed chat UI (`static/index.html`) supporting:
  - 8 one-click sample questions in the sidebar
  - Multi-turn conversation memory
  - Expandable retrieved knowledge source cards (`[FAQ]`, `[TICKET]`, `[GUIDE]`) with similarity scores
  - Clear conversation control
- **Serverless-Ready Vector Store**: Uses Google `gemini-embedding-001` (768-dim) with a compact JSON vector index (`data/vector_store.json`, ~610 KB) and lexical fallback so the app runs cleanly on Vercel Serverless Functions with fast cold starts and zero PyTorch/ChromaDB runtime bloat.
- **CLI Mode**: Interactive terminal chat via `python main.py`.

## Two Supported Modes

This repository supports **both** a lightweight serverless architecture (deployed live on Vercel) and the classic local ChromaDB + HuggingFace + Streamlit stack:

| Mode | Entrypoint | Embeddings & Vector Store | Use Case |
|---|---|---|---|
| **Serverless / Production (Default)** | `app.py` (FastAPI + SSE UI) | Google `gemini-embedding-001` + `data/vector_store.json` | Live Vercel deployment & fast local API/UI |
| **Local Classic RAG** | `local_chroma/streamlit_app.py` | Local `all-MiniLM-L6-v2` + `ChromaDB` (`chroma_store/`) | Full local vector DB + Streamlit portfolio demo |

## Architecture

```
User question
     │
     ▼
Query Embedding (gemini-embedding-001) + Lexical Fallback
     │
     ▼
Merged Retriever (top-3 from each collection in data/vector_store.json)
  ├── faq      (25 FAQ entries from data/faq.csv)
  ├── tickets  (19 resolved support tickets from data/tickets.db)
  └── guides   (37 chunks from data/telecom_guide.pdf)
     │
     ▼
ChatPromptTemplate + History → Qwen3.8-27B (Groq) → Streamed Answer + Sources
```

## Project Structure

```
.
├── app.py                # FastAPI web server & Vercel entrypoint
├── main.py               # Interactive CLI entry point
├── rag_chain.py          # LangChain RAG pipeline & streaming helpers
├── retriever.py          # Merged 3-collection retriever
├── vector_store.py       # Gemini embedding client + JSON vector store
├── ingest_faq.py         # Ingests data/faq.csv → vector_store.json
├── ingest_tickets.py     # Ingests resolved tickets from data/tickets.db
├── ingest_pdf.py         # Ingests chunked data/telecom_guide.pdf
├── ingest_all.py         # Runs all three ingestion scripts
├── static/
│   ├── index.html        # Chat web UI
│   ├── styles.css        # Responsive styling
│   └── app.js            # SSE streaming client & source inspector
├── data/
│   ├── faq.csv           # Synthetic FAQ dataset
│   ├── tickets.db        # Synthetic SQLite ticket database
│   ├── telecom_guide.pdf # Telecom Technical Reference Guide
│   └── vector_store.json # Pre-computed embeddings index
├── vercel.json           # Vercel Python function config
├── requirements.txt      # Runtime dependencies for Vercel & pip
├── pyproject.toml        # Project metadata & optional ingest dependencies
└── .env.example          # Environment variable template
```

## Prerequisites

- Python 3.11+
- A [Groq API key](https://console.groq.com) (`GROQ_API_KEY`)
- A [Google AI Studio / Gemini API key](https://aistudio.google.com/) (`GOOGLE_API_KEY`)

## Local Setup

1. **Clone the repository and install dependencies**

   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # macOS/Linux:       source .venv/bin/activate
   pip install -r requirements.txt
   ```

   *(Optional, only needed if re-ingesting `data/telecom_guide.pdf`)*:
   ```bash
   pip install ".[ingest]"
   ```

2. **Configure environment variables**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your keys:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GOOGLE_API_KEY=your_google_api_key_here
   ```

3. **Run the web app locally**

   ```bash
   uvicorn app:app --reload
   ```

   Open `http://127.0.0.1:8000` in your browser.

4. **Run the CLI chatbot (optional)**

   ```bash
   python main.py
   ```

## Running the Classic ChromaDB + Streamlit Edition (Local)

If you want to run the standard local **ChromaDB + HuggingFace (`all-MiniLM-L6-v2`) + Streamlit** stack:

1. **Install local dependencies**

   ```bash
   pip install -r requirements-local.txt
   ```

2. **Ingest data into ChromaDB (`chroma_store/`)**

   ```bash
   python local_chroma/ingest_all.py
   ```

3. **Run the Streamlit UI or Chroma CLI**

   ```bash
   streamlit run local_chroma/streamlit_app.py
   # Or CLI mode:
   python local_chroma/cli.py
   ```

## Re-Ingesting Data

A pre-computed `data/vector_store.json` is included so the app works immediately out of the box. If you update `faq.csv`, `tickets.db`, or `telecom_guide.pdf`, re-run:

```bash
python ingest_all.py
```

Or re-run an individual source script (`ingest_faq.py`, `ingest_tickets.py`, `ingest_pdf.py`).

## Deploying to Vercel

1. Push this directory as the repository root to GitHub (ensure `.env` is never committed).
2. Import the repository in Vercel (framework preset: **FastAPI** / **Python**).
3. Add the environment variables in Vercel Project Settings:
   - `GROQ_API_KEY`
   - `GOOGLE_API_KEY`
4. Deploy. `vercel.json` configures `app.py` with `maxDuration: 60` and excludes local virtual environments and secrets from the deployment bundle.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the chat web UI |
| `GET` | `/api/health` | Returns collection counts, model names, and env status |
| `GET` | `/api/samples` | Returns the 8 sidebar sample questions |
| `POST` | `/api/chat` | Streams `sources`, `token`, and `done` SSE events |
| `POST` | `/api/chat/sync` | Non-streaming JSON endpoint returning `answer` and `sources` |
