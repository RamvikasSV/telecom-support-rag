"""
Ingests resolved tickets from data/tickets.db into the 'tickets' ChromaDB collection.
Usage: python local_chroma/ingest_tickets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingest_tickets import load_ticket_documents
from local_chroma.config import DATA_DIR, ingest_into_chroma, to_documents


def main() -> int:
    docs = to_documents(load_ticket_documents(DATA_DIR / "tickets.db"))
    count = ingest_into_chroma("tickets", docs)
    print(f"Chroma 'tickets' collection: {count} vectors stored.")
    return count


if __name__ == "__main__":
    main()
