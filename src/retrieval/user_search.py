from typing import Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
)


class UserDocumentSearcher:

    def __init__(
        self,
        qdrant_client: QdrantClient,
        embedding_model,
        collection_name: str = "researchlens_documents",
    ):
        self.client = qdrant_client
        self.embedding_model = embedding_model
        self.collection_name = collection_name

    def search(
        self,
        query: str,
        user_id: str,
        document_id: Optional[str] = None,
        top_k: int = 10,
    ) -> List[Dict]:

        query_vector = self.embedding_model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()

        # Private uploads remain restricted to their owner. Official
        # documentation is a shared, read-only knowledge base for all users.
        private_conditions = [
            FieldCondition(key="source_type", match=MatchValue(value="user_document")),
            FieldCondition(key="user_id", match=MatchValue(value=user_id)),
        ]
        if document_id:
            private_conditions.append(
                FieldCondition(key="document_id", match=MatchValue(value=document_id))
            )

        private_results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=Filter(must=private_conditions),
            limit=top_k,
            with_payload=True,
        ).points

        public_results = []
        if not document_id:
            public_results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=Filter(
                    must=[
                        FieldCondition(
                            key="source_type",
                            match=MatchValue(value="official_documentation"),
                        )
                    ]
                ),
                limit=top_k,
                with_payload=True,
            ).points

        results = sorted(
            [*private_results, *public_results],
            key=lambda result: result.score,
            reverse=True,
        )[:top_k]

        documents = []

        for result in results:

            payload = result.payload or {}

            documents.append(
                {
                    "id": str(result.id),
                    "dense_score": float(result.score),
                    "text": payload.get("text", ""),
                    "document_id": payload.get(
                        "document_id"
                    ),
                    "document_name": payload.get("document_name") or payload.get("title") or payload.get("library", ""),
                    "user_id": payload.get(
                        "user_id"
                    ),
                    "page": payload.get("page"),
                    "chunk_id": payload.get(
                        "chunk_id"
                    ),
                    "chunk_index": payload.get(
                        "chunk_index"
                    ),
                    "source_type": payload.get(
                        "source_type"
                    ),
                }
            )

        return documents