import logging
from pathlib import Path
from typing import List, Dict, Tuple

from pypdf import PdfReader
from docx import Document

logger = logging.getLogger(__name__)

class DocumentParser:
    """
    Parses supported user-uploaded documents into structured pages/sections.
    """

    SUPPORTED_EXTENSIONS = {
        ".pdf",
        ".docx",
        ".txt",
        ".md",
    }

    def parse(self, file_path: str) -> List[Dict]:
        pages, _ = self.parse_with_metadata(file_path)
        return pages

    def parse_with_metadata(self, file_path: str) -> Tuple[List[Dict], Dict]:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {extension}. "
                f"Supported types: {self.SUPPORTED_EXTENSIONS}"
            )

        if extension == ".pdf":
            pages = self._parse_pdf(path)
        elif extension == ".docx":
            pages = self._parse_docx(path)
        elif extension in {".txt", ".md"}:
            pages = self._parse_text(path)
        else:
            raise ValueError(f"Unsupported extension: {extension}")
            
        if not pages:
            raise ValueError("No extractable text found in document.")
            
        total_chars = sum(len(p.get("text", "")) for p in pages)
        metadata = {
            "page_count": len(pages),
            "total_characters": total_chars
        }
        
        return pages, metadata

    def _parse_pdf(self, path: Path) -> List[Dict]:
        try:
            reader = PdfReader(str(path))
            if reader.is_encrypted:
                raise ValueError("Password-protected PDFs are not supported.")
        except Exception as e:
            if "password" in str(e).lower() or "encrypted" in str(e).lower():
                raise ValueError("Password-protected PDFs are not supported.") from e
            raise ValueError(f"Failed to parse PDF: {e}") from e

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as e:
                logger.warning(f"Failed to extract text from page {page_number}: {e}")
                continue

            text = text.strip()

            if not text:
                continue

            pages.append({
                "page": page_number,
                "text": text,
                "source": path.name,
            })

        return pages

    def _parse_docx(self, path: Path) -> List[Dict]:
        try:
            document = Document(str(path))
        except Exception as e:
            raise ValueError(f"Failed to parse DOCX: {e}") from e

        paragraphs = []

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()

            if text:
                paragraphs.append(text)

        full_text = "\n\n".join(paragraphs)

        if not full_text:
            return []

        return [{
            "page": 1,
            "text": full_text,
            "source": path.name,
        }]

    def _parse_text(self, path: Path) -> List[Dict]:
        try:
            text = path.read_text(
                encoding="utf-8",
                errors="ignore"
            ).strip()
        except Exception as e:
            raise ValueError(f"Failed to read text file: {e}") from e

        if not text:
            return []

        return [{
            "page": 1,
            "text": text,
            "source": path.name,
        }]