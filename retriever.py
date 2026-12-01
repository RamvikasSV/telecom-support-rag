"""
Builds a merged retriever across all three vector store collections:
  - faq     : FAQ entries (no chunking — 1 row = 1 doc)
  - tickets : resolved support tickets (no chunking — 1 ticket = 1 doc)
  - guides  : PDF guide chunks (RecursiveCharacterTextSplitter applied at ingest)
"""
from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from vector_store import (
    embed_query,
    get_cached_store,
    search_collection,
)


def retrieve_with_sources(
    query: str,
    k_faq: int = 3,
    k_tickets: int = 3,
    k_guides: int = 3,
) -> tuple[list[Document], list[dict[str, Any]]]:
    """Retrieve merged top-k documents across FAQ, tickets, and guides."""
    store = get_cached_store()
    query_embedding = embed_query(query)

    merged_docs: list[Document] = []
    sources_meta: list[dict[str, Any]] = []

    for collection, k in (("faq", k_faq), ("tickets", k_tickets), ("guides", k_guides)):
        hits = search_collection(
            collection=collection,
            query=query,
            query_embedding=query_embedding,
            k=k,
            store=store,
        )
        for rec, score in hits:
            metadata = dict(rec.get("metadata", {}))
            content = rec["content"]
            merged_docs.append(Document(page_content=content, metadata=metadata))
            sources_meta.append(
                {
                    "collection": collection,
                    "source": metadata.get("source", collection),
                    "score": round(float(score), 4),
                    "metadata": metadata,
                    "snippet": content[:260] + ("..." if len(content) > 260 else ""),
                }
            )

    return merged_docs, sources_meta


def build_retriever(
    k_faq: int = 3,
    k_tickets: int = 3,
    k_guides: int = 3,
) -> RunnableLambda:
    """Return a LangChain RunnableLambda merging top-k docs from all collections."""

    def retrieve(query: str) -> list[Document]:
        docs, _ = retrieve_with_sources(
            query=query,
            k_faq=k_faq,
            k_tickets=k_tickets,
            k_guides=k_guides,
        )
        return docs

    return RunnableLambda(retrieve)
