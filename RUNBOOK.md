# Operations & Demo Runbook — Telecom Support RAG Chatbot

Step-by-step commands for running, ingesting, testing, and verifying both the **Vercel Serverless (FastAPI)** edition and the **Classic Local (ChromaDB + HuggingFace + Streamlit)** edition.

---

## 0. First-Time Environment Setup

1. Create `.env` from `.env.example` inside `11_project_telecom_chatbot/`:
   ```powershell
   copy .env.example .env
   ```
2. Fill in `GROQ_API_KEY` and `GOOGLE_API_KEY` in `.env` (never commit `.env`).

---

## 1. FastAPI + SSE Web UI (Production / Serverless Edition)

**From `11_project_telecom_chatbot\`:**
```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

**From parent `Rag-Lanchain\` folder:**
```powershell
cd 11_project_telecom_chatbot; .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

- Open in browser: `http://127.0.0.1:8000`
- Live Vercel URL: `https://telecom-support-rag.vercel.app`

---

## 2. Classic ChromaDB + HuggingFace + Streamlit UI (Local Edition)

> **Tip for live demos:** Start this 2 minutes early and send 1 warmup question so `torch`, `all-MiniLM-L6-v2`, and `Chroma` stay cached in RAM via `@st.cache_resource`.

**From parent `Rag-Lanchain\` folder:**
```powershell
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m streamlit run 11_project_telecom_chatbot\local_chroma\streamlit_app.py --browser.gatherUsageStats false
```

**From `11_project_telecom_chatbot\`:**
```powershell
$env:HF_HUB_OFFLINE="1"
..\.venv\Scripts\python.exe -m streamlit run local_chroma/streamlit_app.py --browser.gatherUsageStats false
```

- Open in browser: `http://localhost:8501`

---

## 3. Interactive CLI Chatbots

**Lightweight Gemini-Embeddings CLI (`main.py`):**
```powershell
# From 11_project_telecom_chatbot\
.\.venv\Scripts\python.exe main.py

# From Rag-Lanchain\
.\11_project_telecom_chatbot\.venv\Scripts\python.exe 11_project_telecom_chatbot\main.py
```

**Classic ChromaDB + MiniLM CLI (`local_chroma/cli.py`):**
```powershell
# From 11_project_telecom_chatbot\
$env:HF_HUB_OFFLINE="1"
..\.venv\Scripts\python.exe local_chroma/cli.py

# From Rag-Lanchain\
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe 11_project_telecom_chatbot\local_chroma\cli.py
```

---

## 4. Re-Ingesting Data (When CSV / SQLite / PDF Changes)

**JSON Vector Store (`data/vector_store.json` + `data/corpus.json`):**
```powershell
# From 11_project_telecom_chatbot\ (uses root venv which has pypdf)
..\.venv\Scripts\python.exe ingest_all.py

# Or individual sources:
..\.venv\Scripts\python.exe ingest_faq.py
..\.venv\Scripts\python.exe ingest_tickets.py
..\.venv\Scripts\python.exe ingest_pdf.py
```

**Local ChromaDB Store (`chroma_store/`):**
```powershell
# From 11_project_telecom_chatbot\
..\.venv\Scripts\python.exe local_chroma/ingest_all.py

# Or individual sources:
..\.venv\Scripts\python.exe local_chroma/ingest_faq.py
..\.venv\Scripts\python.exe local_chroma/ingest_tickets.py
..\.venv\Scripts\python.exe local_chroma/ingest_pdf.py
```

---

## 5. Endpoint & API Smoke Tests (`curl.exe`)

**Local FastAPI (`http://127.0.0.1:8000`):**
```powershell
# 1. Health & collection counts
curl.exe -s http://127.0.0.1:8000/api/health

# 2. Sidebar sample questions
curl.exe -s http://127.0.0.1:8000/api/samples

# 3. Synchronous RAG query (answer + 9 retrieved sources)
curl.exe -s -X POST http://127.0.0.1:8000/api/chat/sync `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"My phone shows SIM not detected after a restart\"}"

# 4. Real-time SSE streaming query
curl.exe -N -X POST http://127.0.0.1:8000/api/chat `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"How do I activate international roaming?\"}"
```

**Live Vercel Production (`https://telecom-support-rag.vercel.app`):**
```powershell
curl.exe -s https://telecom-support-rag.vercel.app/api/health
curl.exe -s -X POST https://telecom-support-rag.vercel.app/api/chat/sync `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"Why is my mobile internet so slow?\"}"
```

---

## 6. Git Verification & Push

```powershell
# From 11_project_telecom_chatbot\
git status -s
git push origin main

# Or from Rag-Lanchain\
git -C 11_project_telecom_chatbot push origin main
```
