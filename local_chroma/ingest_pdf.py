"""
Ingests chunked data/telecom_guide.pdf into the 'guides' ChromaDB collection.
Usage: python local_chroma/ingest_pdf.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingest_pdf import load_pdf_documents
from local_chroma.config import DATA_DIR, ingest_into_chroma, to_documents


def main() -> int:
    docs = to_documents(load_pdf_documents(DATA_DIR / "telecom_guide.pdf"))
    count = ingest_into_chroma("guides", docs)
    print(f"Chroma 'guides' collection: {count} vectors stored.")
    return count


if __name__ == "__main__":
    main()
