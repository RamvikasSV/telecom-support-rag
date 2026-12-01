"""
Convenience script to ingest all three knowledge sources into data/vector_store.json:
  1. data/faq.csv
  2. data/tickets.db
  3. data/telecom_guide.pdf
"""
from ingest_faq import main as ingest_faq
from ingest_pdf import main as ingest_pdf
from ingest_tickets import main as ingest_tickets


def main() -> None:
    faq_count = ingest_faq()
    tickets_count = ingest_tickets()
    guides_count = ingest_pdf()
    print(
        f"\nIngestion complete: {faq_count} FAQs, "
        f"{tickets_count} tickets, {guides_count} guide chunks."
    )


if __name__ == "__main__":
    main()
