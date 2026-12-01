"""
Builds the RAG chain:
  merged retriever -> prompt -> Qwen3.8-27B on Groq -> string output
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

from retriever import build_retriever, retrieve_with_sources

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GROQ_MODEL = "qwen/qwen3.8-27b"

SYSTEM_PROMPT = """You are a helpful and professional telecom customer care assistant.
Your job is to help customers resolve technical, billing, SIM, roaming, and account issues with their mobile service.

Use ONLY the context below to answer the customer's question.
The context comes from three sources:
- FAQ entries (general policy and how-to information)
- Past support tickets (real resolved cases with step-by-step resolutions)
- Technical reference guides (detailed troubleshooting and network procedures)

Provide clear, actionable, step-by-step guidance when applicable.
If the context does not contain enough information to answer confidently, say so clearly \
and suggest the customer call 611 or use the MyTelecom app.

Context:
{context}
"""


def _format_docs(docs: list[Document]) -> str:
    sections = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown").upper()
        sections.append(f"[{source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def _build_llm() -> ChatGroq:
    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=45,
        max_retries=2,
    )


def _format_history(history: list[dict[str, str]] | None) -> list[BaseMessage]:
    if not history:
        return []
    messages: list[BaseMessage] = []
    for item in history[-6:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _build_retrieval_query(
    question: str, history: list[dict[str, str]] | None = None
) -> str:
    """Include last user turn when a follow-up question is very short."""
    if not history or len(question.split()) >= 5:
        return question
    for item in reversed(history):
        if item.get("role") == "user" and item.get("content"):
            return f"{item['content']} {question}"
    return question


def build_chain():
    """Single-turn LangChain runnable compatible with CLI (main.py)."""
    retriever = build_retriever()
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    llm = _build_llm()

    return (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def prepare_rag_stream(
    question: str,
    history: list[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], Iterator[str]]:
    """Retrieve sources and return (sources_metadata, text_chunk_iterator)."""
    retrieval_query = _build_retrieval_query(question, history)
    docs, sources_meta = retrieve_with_sources(retrieval_query)
    context_text = _format_docs(docs)
    chat_history = _format_history(history)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])
    chain = prompt | _build_llm() | StrOutputParser()
    stream = chain.stream({
        "context": context_text,
        "history": chat_history,
        "question": question,
    })
    return sources_meta, stream


def answer_question(
    question: str,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run full RAG synchronously and return answer + retrieved sources."""
    sources_meta, stream = prepare_rag_stream(question, history=history)
    answer = "".join(stream)
    return {"answer": answer, "sources": sources_meta}
