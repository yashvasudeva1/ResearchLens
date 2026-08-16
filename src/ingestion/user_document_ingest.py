import hashlib
import uuid
from pathlib import Path
from typing import List, Dict

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from src.ingestion.document_parser import DocumentParser
from src.ingestion.chunker import DocumentChunker


class UserDocumentIngestor:

    def __init__(
        self,
        qdrant_client: QdrantClient,
        embedding_model,
        collection_name: str = "researchlens_documents",
    ):
        self.client = qdrant_client
        self.embedding_model = embedding_model
        self.collection_name = collection_name

        self.parser = DocumentParser()
        self.chunker = DocumentChunker()

    def ingest(
        self,
        file_path: str,
        user_id: str,
    ) -> Dict:

        path = Path(file_path)

        document_id = str(uuid.uuid4())

        pages = self.parser.parse(str(path))

        if not pages:
            raise ValueError(
                "No readable text was found in the document."
            )

        chunks = self.chunker.chunk(pages)

        if not chunks:
            raise ValueError(
                "Document produced no chunks."
            )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        points = []

        for chunk, embedding in zip(
            chunks,
            embeddings
        ):

            chunk_id = str(uuid.uuid4())

            payload = {
                "document_id": document_id,
                "document_name": path.name,
                "source_type": "user_document",
                "user_id": user_id,
                "chunk_id": chunk_id,
                "chunk_index": chunk["chunk_index"],
                "page": chunk["page"],
                "text": chunk["text"],
            }

            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding.tolist(),
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

        return {
            "document_id": document_id,
            "document_name": path.name,
            "user_id": user_id,
            "pages": len(pages),
            "chunks": len(chunks),
        }