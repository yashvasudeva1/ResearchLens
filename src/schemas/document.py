from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict

class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    chunk_count: int
    page_count: int
    duplicate: bool = False

class DocumentListItem(BaseModel):
    document_id: str
    filename: str
    status: str
    chunks: int = Field(alias="chunk_count", default=0)
    page_count: int = 0
    created_at: datetime

    model_config = ConfigDict(populate_by_name=True)

class DocumentDetail(BaseModel):
    document_id: str
    filename: str
    status: str
    chunks: int = Field(alias="chunk_count", default=0)
    page_count: int = 0
    error: str | None = Field(alias="error_message", default=None)
    created_at: datetime

    model_config = ConfigDict(populate_by_name=True)

class DuplicateDocumentResponse(BaseModel):
    duplicate: bool = True
    document_id: str
    status: str = "already_exists"
