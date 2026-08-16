"""Rebuild user-upload vectors from files recorded in the local database."""
from pathlib import Path

from src.core.db import SessionLocal, init_db
from src.ingestion.ingest import DocumentIngestionService
from src.models.document import Document


def main() -> None:
    init_db()
    db = SessionLocal()
    ingestion = DocumentIngestionService()
    rebuilt = 0
    try:
        for document in db.query(Document).all():
            if not Path(document.file_path).is_file():
                document.status = "failed"
                document.error_message = "Uploaded file is missing; re-upload the document."
                continue
            ingestion.delete_document(document.id)
            result = ingestion.ingest(
                file_path=document.file_path,
                user_id=document.user_id,
                document_id=document.id,
                filename=document.original_filename,
            )
            document.status = "ready"
            document.chunk_count = result["chunk_count"]
            document.page_count = result["page_count"]
            document.error_message = None
            rebuilt += 1
        db.commit()
    finally:
        db.close()
    print(f"Rebuilt vectors for {rebuilt} user document(s).")


if __name__ == "__main__":
    main()