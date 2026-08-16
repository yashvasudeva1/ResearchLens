import hashlib
import uuid
import time
from typing import Dict, Any

from qdrant_client.models import PointStruct

from src.core.config import get_settings
from src.core.qdrant import get_qdrant_client
from src.core.models import get_embedding_model

from src.ingestion.document_parser import DocumentParser
from src.ingestion.chunker import DocumentChunker

settings = get_settings()


class DocumentIngestionService:

    def __init__(self):
        self.parser = DocumentParser()
        self.chunker = DocumentChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        # Heavy resources are deferred to first use via properties
        # to avoid import-time side effects (Qdrant lock, model loading)
        self._embedding_model = None
        self._client = None

    @property
    def embedding_model(self):
        if self._embedding_model is None:
            self._embedding_model = get_embedding_model()
        return self._embedding_model

    @property
    def client(self):
        if self._client is None:
            self._client = get_qdrant_client()
        return self._client

    @staticmethod
    def calculate_hash(file_path: str) -> str:
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as file:
            while True:
                data = file.read(1024 * 1024)
                if not data:
                    break
                sha256.update(data)
        return sha256.hexdigest()

    def ingest(
        self,
        file_path: str,
        user_id: str,
        document_id: str,
        filename: str,
    ) -> Dict[str, Any]:
        t0 = time.time()
        
        pages, metadata = self.parser.parse_with_metadata(file_path)
        
        chunks = self.chunker.chunk(pages, document_id=document_id)

        if not chunks:
            raise ValueError("No text could be extracted from the document.")

        texts = [chunk["text"] for chunk in chunks]

        t1 = time.time()
        
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        
        t2 = time.time()

        points = []
        for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            point_id = str(uuid.uuid4())

            payload = {
                "document_id": document_id,
                "document_name": filename,
                "source_type": "user_document",
                "user_id": user_id,
                "chunk_id": chunk.get("chunk_id", f"{document_id}_{index}"),
                "chunk_index": chunk.get("chunk_index", index),
                "page": chunk.get("page"),
                "text": chunk["text"],
                "section": chunk.get("section", ""),
            }

            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding.tolist(),
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=settings.qdrant_collection,
            points=points,
        )

        return {
            "document_id": document_id,
            "chunk_count": len(points),
            "file_hash": self.calculate_hash(file_path),
            "page_count": metadata.get("page_count", len(pages)),
            "processing_time": round(t1 - t0, 3),
            "embedding_time": round(t2 - t1, 3),
        }

    def delete_document(self, document_id: str):
        from qdrant_client.models import (
            Filter,
            FieldCondition,
            MatchValue,
        )

        document_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(
                        value=document_id
                    ),
                )
            ]
        )

        self.client.delete(
            collection_name=settings.qdrant_collection,
            points_selector=document_filter,
        )