"""
Ingests data/faq.csv into the 'faq' collection of data/vector_store.json.
Run once (or whenever the CSV changes): python ingest_faq.py
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from vector_store import BASE_DIR, upsert_documents

COLLECTION = "faq"
CSV_PATH = BASE_DIR / "data" / "faq.csv"


def load_faq_documents(csv_path: Path = CSV_PATH) -> list[tuple[str, dict[str, Any]]]:
    docs: list[tuple[str, dict[str, Any]]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            content = f"Q: {row['question']}\nA: {row['answer']}"
            metadata = {
                "source": "faq",
                "category": row["category"],
                "faq_id": str(row["id"]),
            }
            docs.append((content, metadata))
    return docs


def main() -> int:
    print("Loading FAQ documents...")
    docs = load_faq_documents(CSV_PATH)
    print(f"  {len(docs)} FAQ entries loaded.")
    print(f"Embedding and storing in '{COLLECTION}' collection...")
    count = upsert_documents(COLLECTION, docs)
    print(f"  Done. {count} vectors stored.")
    return count


if __name__ == "__main__":
    main()
