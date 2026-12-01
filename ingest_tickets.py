"""
Ingests resolved tickets from data/tickets.db into the 'tickets' collection of data/vector_store.json.
Run once (or after adding new tickets): python ingest_tickets.py
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from vector_store import BASE_DIR, upsert_documents

COLLECTION = "tickets"
DB_PATH = BASE_DIR / "data" / "tickets.db"


def load_ticket_documents(db_path: Path = DB_PATH) -> list[tuple[str, dict[str, Any]]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM tickets WHERE status = 'resolved'"
    ).fetchall()
    conn.close()

    docs: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        content = (
            f"Issue: {row['issue_type']}\n"
            f"Description: {row['description']}\n"
            f"Resolution: {row['resolution']}"
        )
        metadata = {
            "source": "ticket",
            "ticket_id": row["ticket_id"],
            "category": row["category"],
            "status": row["status"],
        }
        docs.append((content, metadata))
    return docs


def main() -> int:
    print("Loading ticket documents from SQLite...")
    docs = load_ticket_documents(DB_PATH)
    print(f"  {len(docs)} resolved tickets loaded.")
    print(f"Embedding and storing in '{COLLECTION}' collection...")
    count = upsert_documents(COLLECTION, docs)
    print(f"  Done. {count} vectors stored.")
    return count


if __name__ == "__main__":
    main()
