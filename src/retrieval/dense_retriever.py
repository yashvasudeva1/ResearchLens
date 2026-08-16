from typing import Any

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


class DenseRetriever:
    """
    Dense vector retriever for ResearchLens.

    Responsibilities:
    1. Load the embedding model.
    2. Convert a query into an embedding.
    3. Search Qdrant.
    4. Return ranked documentation chunks.
    """

    def __init__(
        self,
        embedding_model: str,
        collection_name: str,
        qdrant_path: str = "data/qdrant",
    ):

        self.embedding_model_name = (
            embedding_model
        )

        self.collection_name = (
            collection_name
        )

        print(
            f"Loading embedding model: "
            f"{embedding_model}"
        )

        self.model = SentenceTransformer(
            embedding_model
        )

        self.embedding_dimension = (
            self.model.get_embedding_dimension()
        )

        print(
            f"Embedding dimension: "
            f"{self.embedding_dimension}"
        )

        print(
            f"Connecting to Qdrant: "
            f"{qdrant_path}"
        )

        self.client = QdrantClient(
            path=qdrant_path
        )

        self._validate_collection()

    def _validate_collection(self):

        collections = [
            collection.name
            for collection in (
                self.client
                .get_collections()
                .collections
            )
        ]

        if self.collection_name not in collections:

            raise RuntimeError(
                f"Qdrant collection "
                f"'{self.collection_name}' "
                f"does not exist."
            )

        collection_info = (
            self.client.get_collection(
                self.collection_name
            )
        )

        print(
            f"Qdrant collection ready: "
            f"{self.collection_name}"
        )

        print(
            f"Indexed vectors: "
            f"{collection_info.points_count}"
        )

    def embed_query(
        self,
        query: str,
    ):

        if not query.strip():

            raise ValueError(
                "Query cannot be empty."
            )

        embedding = self.model.encode(
            query,

            normalize_embeddings=True,

            convert_to_numpy=True,
        )

        return embedding

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
        library: str | None = None,
    ) -> list[dict[str, Any]]:

        if top_k <= 0:

            raise ValueError(
                "top_k must be greater than 0."
            )

        query_vector = self.embed_query(
            query
        )

        query_filter = None

        if library:

            query_filter = {
                "must": [
                    {
                        "key": "library_id",
                        "match": {
                            "value": library
                        },
                    }
                ]
            }

        search_result = (
            self.client.query_points(
                collection_name=(
                    self.collection_name
                ),

                query=query_vector.tolist(),

                query_filter=query_filter,

                limit=top_k,

                score_threshold=score_threshold,

                with_payload=True,
            )
        )

        results = []

        for rank, point in enumerate(
            search_result.points,
            start=1
        ):

            payload = point.payload or {}

            results.append({

                "rank": rank,

                "score": float(
                    point.score
                ),

                "chunk_id": str(
                    point.id
                ),

                "text": payload.get(
                    "text",
                    ""
                ),

                "library": payload.get(
                    "library",
                    ""
                ),

                "library_id": payload.get(
                    "library_id",
                    ""
                ),

                "title": payload.get(
                    "title",
                    ""
                ),

                "url": payload.get(
                    "url",
                    ""
                ),

                "section": payload.get(
                    "section",
                    ""
                ),

                "document_id": payload.get(
                    "document_id",
                    ""
                ),

                "section_index": payload.get(
                    "section_index",
                    0
                ),

                "chunk_index": payload.get(
                    "chunk_index",
                    0
                ),
            })

        return results