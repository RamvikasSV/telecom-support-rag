"""
FastAPI web application for the Telecom Support RAG Chatbot.
Deployable on Vercel and runnable locally with: uvicorn app:app --reload
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_chain import GROQ_MODEL, answer_question, prepare_rag_stream
from vector_store import EMBED_MODEL, get_cached_store

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
load_dotenv(BASE_DIR / ".env")

SAMPLE_QUESTIONS = [
    "Why is my mobile internet so slow?",
    "My calls keep dropping — what should I do?",
    "How do I activate international roaming?",
    "Why is my bill higher than usual this month?",
    "My phone shows SIM not detected after a restart",
    "How do I enable Wi-Fi calling?",
    "I was charged for roaming but had a bundle active",
    "How do I unlock my phone for another network?",
]

app = FastAPI(
    title="Telecom Support RAG Chatbot",
    description="RAG-powered telecom customer care assistant using Qwen3.8-27B on Groq.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)


def _sse_event(event: str, data: dict | list) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    store = get_cached_store()
    counts = {name: len(records) for name, records in store.items()}
    return {
        "status": "ok",
        "model": GROQ_MODEL,
        "embedding_model": EMBED_MODEL,
        "collections": counts,
        "total_documents": sum(counts.values()),
        "env_configured": {
            "groq": bool(os.environ.get("GROQ_API_KEY", "").strip()),
            "google": bool(os.environ.get("GOOGLE_API_KEY", "").strip()),
        },
    }


@app.get("/api/samples")
def get_samples() -> dict[str, list[str]]:
    return {"samples": SAMPLE_QUESTIONS}


@app.post("/api/chat")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    history_dicts = [m.model_dump() for m in req.history]

    def event_generator():
        if not os.environ.get("GROQ_API_KEY", "").strip():
            yield _sse_event(
                "error",
                {"message": "GROQ_API_KEY is not configured on the server."},
            )
            return
        try:
            sources_meta, token_stream = prepare_rag_stream(
                question=question,
                history=history_dicts,
            )
            yield _sse_event("sources", {"sources": sources_meta})
            for chunk in token_stream:
                if chunk:
                    yield _sse_event("token", {"token": chunk})
            yield _sse_event("done", {"status": "complete"})
        except Exception as exc:
            yield _sse_event(
                "error",
                {
                    "message": (
                        "Unable to generate a response right now. "
                        f"Details: {exc}"
                    )
                },
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/chat/sync")
def chat_sync(req: ChatRequest) -> dict:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not os.environ.get("GROQ_API_KEY", "").strip():
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured on the server.",
        )
    history_dicts = [m.model_dump() for m in req.history]
    return answer_question(question=question, history=history_dicts)
