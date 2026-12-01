"""
Ingests data/faq.csv into the 'faq' ChromaDB collection.
Usage: python local_chroma/ingest_faq.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingest_faq import load_faq_documents
from local_chroma.config import DATA_DIR, ingest_into_chroma, to_documents


def main() -> int:
    docs = to_documents(load_faq_documents(DATA_DIR / "faq.csv"))
    count = ingest_into_chroma("faq", docs)
    print(f"Chroma 'faq' collection: {count} vectors stored.")
    return count


if __name__ == "__main__":
    main()
