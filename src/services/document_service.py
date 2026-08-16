import os
import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import get_settings
from src.models.document import Document
from src.ingestion.ingest import DocumentIngestionService

settings = get_settings()

class DocumentService:
    def __init__(self):
        self._ingestion = None
        Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)

    @property
    def ingestion(self):
        """Lazy init to avoid import-time Qdrant client creation."""
        if self._ingestion is None:
            self._ingestion = DocumentIngestionService()
        return self._ingestion

    def check_duplicate(self, db: Session, user_id: str, file_hash: str) -> Document | None:
        statement = select(Document).where(
            Document.user_id == user_id,
            Document.file_hash == file_hash
        )
        return db.scalar(statement)

    def save_upload(self, db: Session, file, user_id: str):
        document_id = str(uuid.uuid4())
        safe_name = Path(file.filename).name
        extension = Path(safe_name).suffix.lower()
        filename = f"{document_id}{extension}"
        file_path = Path(settings.upload_dir) / filename

        with open(file_path, "wb") as output:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)

        file_size = os.path.getsize(file_path)
        max_size = settings.max_upload_size_mb * 1024 * 1024

        if file_size > max_size:
            file_path.unlink(missing_ok=True)
            raise ValueError("File exceeds maximum allowed size.")

        file_hash = self.ingestion.calculate_hash(str(file_path))

        duplicate_doc = self.check_duplicate(db, user_id, file_hash)
        if duplicate_doc:
            file_path.unlink(missing_ok=True)
            return {
                "duplicate": True,
                "document_id": duplicate_doc.id,
                "status": duplicate_doc.status,
            }

        return {
            "duplicate": False,
            "document_id": document_id,
            "filename": safe_name,
            "file_path": str(file_path),
            "file_hash": file_hash,
            "file_size": file_size,
            "content_type": file.content_type or "application/octet-stream",
        }

    def create_record(self, db: Session, user_id: str, metadata: dict):
        document = Document(
            id=metadata["document_id"],
            user_id=user_id,
            filename=Path(metadata["file_path"]).name,
            original_filename=metadata["filename"],
            file_path=metadata["file_path"],
            file_hash=metadata["file_hash"],
            content_type=metadata["content_type"],
            file_size=metadata["file_size"],
            status="processing",
            page_count=metadata.get("page_count", 0),
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        return document

    def process(self, db: Session, document: Document):
        try:
            result = self.ingestion.ingest(
                file_path=document.file_path,
                user_id=document.user_id,
                document_id=document.id,
                filename=document.original_filename,
            )
            document.status = "ready"
            document.chunk_count = result.get("chunk_count", 0)
            document.page_count = result.get("page_count", document.page_count)
            # Add processing_time if available, some DB models might not have it yet, using setattr
            if "processing_time" in result:
                setattr(document, "processing_time", result["processing_time"])
            document.error_message = None

            db.commit()
            db.refresh(document)
            return document

        except Exception as error:
            document.status = "failed"
            document.error_message = str(error)
            db.commit()
            raise

    def list_documents(self, db: Session, user_id: str):
        statement = select(Document).where(
            Document.user_id == user_id
        ).order_by(Document.created_at.desc())
        return list(db.scalars(statement))

    def get_document(self, db: Session, user_id: str, document_id: str):
        statement = select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
        return db.scalar(statement)

    def delete_document(self, db: Session, user_id: str, document_id: str):
        document = self.get_document(db, user_id, document_id)
        if not document:
            return False

        # Clean up Qdrant vectors
        self.ingestion.delete_document(document.id)

        # Clean up file
        Path(document.file_path).unlink(missing_ok=True)

        # Clean up DB record
        db.delete(document)
        db.commit()

        return True

    def get_document_chunks(self, document_id: str, limit: int = 200) -> list[dict]:
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            client = self.ingestion.client
            filt = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id)
                    )
                ]
            )
            points, _ = client.scroll(
                collection_name=settings.qdrant_collection,
                scroll_filter=filt,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            chunks = []
            for pt in points:
                payload = pt.payload or {}
                chunks.append({
                    "chunk_id": payload.get("chunk_id", str(pt.id)),
                    "chunk_index": payload.get("chunk_index", 0),
                    "page": payload.get("page"),
                    "section": payload.get("section", ""),
                    "text": payload.get("text", ""),
                    "document_name": payload.get("document_name", ""),
                })
            chunks.sort(key=lambda x: (x.get("page") or 0, x.get("chunk_index") or 0))
            return chunks
        except Exception:
            return []