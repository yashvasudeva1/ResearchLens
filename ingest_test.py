from src.core.db import init_db, SessionLocal
from src.services.document_service import DocumentService
import os

init_db()
db = SessionLocal()
service = DocumentService()

class DummyUpload:
    filename = "test.pdf"
    content_type = "application/pdf"
    file = open("test.pdf", "rb")

dummy = DummyUpload()
m = service.save_upload(db, dummy, "test_user_001")

if m.get("duplicate"):
    doc = service.get_document(db, "test_user_001", m["document_id"])
else:
    doc = service.create_record(db, "test_user_001", m)
    service.process(db, doc)

print(f"DOCUMENT_ID={doc.id}")
