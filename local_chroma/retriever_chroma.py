"""
Merged ChromaDB retriever across all three local collections:
  - faq     : FAQ entries (1 row = 1 doc)
  - tickets : resolved support tickets (1 ticket = 1 doc)
  - guides  : PDF guide chunks (RecursiveCharacterTextSplitter applied at ingest)
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from local_chroma.config import get_chroma_collection, get_embeddings


def build_retriever(
    k_faq: int = 3,
    k_tickets: int = 3,
    k_guides: int = 3,
) -> RunnableLambda:
    embeddings = get_embeddings()

    faq_retriever = get_chroma_collection("faq", embeddings).as_retriever(
        search_kwargs={"k": k_faq}
    )
    tickets_retriever = get_chroma_collection("tickets", embeddings).as_retriever(
        search_kwargs={"k": k_tickets}
    )
    guides_retriever = get_chroma_collection("guides", embeddings).as_retriever(
        search_kwargs={"k": k_guides}
    )

    def retrieve(query: str) -> list[Document]:
        return (
            faq_retriever.invoke(query)
            + tickets_retriever.invoke(query)
            + guides_retriever.invoke(query)
        )

    return RunnableLambda(retrieve)
