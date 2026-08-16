from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from src.core.db import get_db
from src.core.security import get_current_user
from src.services.document_service import DocumentService
from src.schemas.document import (
    DocumentUploadResponse,
    DuplicateDocumentResponse,
    DocumentListItem,
    DocumentDetail,
)

router = APIRouter(prefix="/documents", tags=["documents"])

_service = None

def _get_service() -> DocumentService:
    """Lazy singleton — avoids import-time Qdrant client creation."""
    global _service
    if _service is None:
        _service = DocumentService()
    return _service

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

@router.post("/upload", response_model=DocumentUploadResponse | DuplicateDocumentResponse)
def upload_document(
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    extension = ""
    if file.filename:
        extension = "." + file.filename.split(".")[-1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Supported files: PDF, DOCX, TXT and MD.",
        )

    try:
        service = _get_service()
        metadata = service.save_upload(db=db, file=file, user_id=user_id)
        
        if metadata.get("duplicate"):
            # Return duplicate response directly
            return DuplicateDocumentResponse(
                duplicate=True,
                document_id=metadata["document_id"],
                status=metadata["status"],
            )

        document = service.create_record(db=db, user_id=user_id, metadata=metadata)
        service.process(db=db, document=document)

        return DocumentUploadResponse(
            document_id=document.id,
            filename=document.original_filename,
            status=document.status,
            chunk_count=document.chunk_count,
            page_count=getattr(document, "page_count", 0) or 0,
            duplicate=False,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(error),
        )
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document processing failed.",
        )

@router.get("", response_model=list[DocumentListItem])
def list_documents(
    user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    service = _get_service()
    documents = service.list_documents(db, user_id)
    return [
        DocumentListItem(
            document_id=doc.id,
            filename=doc.original_filename,
            status=doc.status,
            chunks=doc.chunk_count or 0,
            page_count=getattr(doc, "page_count", 0) or 0,
            created_at=doc.created_at,
        )
        for doc in documents
    ]

@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(
    document_id: str,
    user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    service = _get_service()
    document = service.get_document(db, user_id, document_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return DocumentDetail(
        document_id=document.id,
        filename=document.original_filename,
        status=document.status,
        chunks=document.chunk_count or 0,
        page_count=getattr(document, "page_count", 0) or 0,
        error=document.error_message,
        created_at=document.created_at,
    )

@router.delete("/{document_id}")
def delete_document(
    document_id: str,
    user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    service = _get_service()
    deleted = service.delete_document(db, user_id, document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return {
        "message": "Document deleted.",
        "document_id": document_id,
    }

@router.get("/{document_id}/chunks")
def get_document_chunks(
    document_id: str,
    user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    service = _get_service()
    document = service.get_document(db, user_id, document_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    chunks = service.get_document_chunks(document_id=document_id)
    return {
        "document_id": document_id,
        "filename": document.original_filename,
        "chunks": chunks,
        "total": len(chunks)
    }