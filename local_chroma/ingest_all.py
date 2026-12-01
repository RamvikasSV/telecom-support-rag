"""
Ingests all three sources (FAQ, tickets, PDF guide) into local ChromaDB.
Usage: python local_chroma/ingest_all.py
"""
from local_chroma.ingest_faq import main as ingest_faq
from local_chroma.ingest_pdf import main as ingest_pdf
from local_chroma.ingest_tickets import main as ingest_tickets


def main() -> None:
    faq_count = ingest_faq()
    tickets_count = ingest_tickets()
    guides_count = ingest_pdf()
    print(
        f"ChromaDB ingestion complete: {faq_count} FAQs, "
        f"{tickets_count} tickets, {guides_count} guide chunks."
    )


if __name__ == "__main__":
    main()
