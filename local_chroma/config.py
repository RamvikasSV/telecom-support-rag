"""
Shared paths and ChromaDB + HuggingFace helper for the local Chroma edition.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_store"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

load_dotenv(PROJECT_ROOT / ".env")


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_chroma_collection(
    collection_name: str,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def to_documents(pairs: list[tuple[str, dict]]) -> list[Document]:
    """Convert (content, metadata) tuples into LangChain Document objects."""
    return [Document(page_content=c, metadata=m) for c, m in pairs]


def ingest_into_chroma(collection_name: str, docs: list[Document]) -> int:
    """Embed and persist LangChain Documents into a Chroma collection."""
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(CHROMA_DIR),
    )
    return vectorstore._collection.count()
