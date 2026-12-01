"""
Ingests data/telecom_guide.pdf into the 'guides' collection of data/vector_store.json.
Run once (or whenever the PDF changes): python ingest_pdf.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pypdf import PdfReader

from vector_store import BASE_DIR, upsert_documents

COLLECTION = "guides"
PDF_PATH = BASE_DIR / "data" / "telecom_guide.pdf"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100


def _split_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Recursive character splitter matching LangChain's separators."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " "],
        )
        return splitter.split_text(text)
    except ImportError:
        chunks: list[str] = []
        start = 0
        length = len(text)
        while start < length:
            end = min(start + chunk_size, length)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= length:
                break
            start = max(end - chunk_overlap, start + 1)
        return chunks


def load_pdf_documents(pdf_path: Path = PDF_PATH) -> list[tuple[str, dict[str, Any]]]:
    reader = PdfReader(str(pdf_path))
    docs: list[tuple[str, dict[str, Any]]] = []
    chunk_index = 0
    for page_num, page in enumerate(reader.pages):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        for chunk in _split_text(page_text):
            docs.append(
                (
                    chunk,
                    {
                        "source": "guide",
                        "page": page_num,
                        "chunk_index": chunk_index,
                    },
                )
            )
            chunk_index += 1
    return docs


def main() -> int:
    print("Loading PDF...")
    docs = load_pdf_documents(PDF_PATH)
    print(f"  {len(docs)} chunks produced.")
    print(f"Embedding and storing in '{COLLECTION}' collection...")
    count = upsert_documents(COLLECTION, docs)
    print(f"  Done. {count} vectors stored.")
    return count


if __name__ == "__main__":
    main()
