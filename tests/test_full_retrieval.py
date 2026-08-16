import sys
from typing import List, Dict, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
)

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder,
)

from rank_bm25 import BM25Okapi


QDRANT_PATH = "data/qdrant"
COLLECTION_NAME = "researchlens_documents"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def print_line():
    print("=" * 80)


def normalize_scores(scores: List[float]) -> List[float]:

    if not scores:
        return []

    minimum = min(scores)
    maximum = max(scores)

    if maximum == minimum:
        return [1.0] * len(scores)

    return [
        (score - minimum) / (maximum - minimum)
        for score in scores
    ]


def tokenize(text: str) -> List[str]:

    return (
        text.lower()
        .replace("\n", " ")
        .split()
    )


def connect_qdrant():

    print()
    print_line()
    print("CONNECTING TO QDRANT")
    print_line()

    client = QdrantClient(
        path=QDRANT_PATH
    )

    collections = client.get_collections()

    collection_names = [
        collection.name
        for collection in collections.collections
    ]

    print(
        f"Collections: {collection_names}"
    )

    if COLLECTION_NAME not in collection_names:

        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' "
            "does not exist."
        )

    collection = client.get_collection(
        COLLECTION_NAME
    )

    print(
        f"Collection points: "
        f"{collection.points_count}"
    )

    print(
        f"Vector configuration: "
        f"{collection.config.params.vectors}"
    )

    print("\nQdrant connection OK.")

    return client


def load_models():

    print()
    print_line()
    print("LOADING MODELS")
    print_line()

    print(
        f"Embedding model: "
        f"{EMBEDDING_MODEL}"
    )

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    test_embedding = embedding_model.encode(
        "ResearchLens test",
        normalize_embeddings=True,
    )

    dimension = len(test_embedding)

    print(
        f"Embedding dimension: {dimension}"
    )

    if dimension != 384:

        raise RuntimeError(
            f"Expected 384 dimensions, "
            f"got {dimension}."
        )

    print(
        f"\nReranker model: "
        f"{RERANKER_MODEL}"
    )

    reranker = CrossEncoder(
        RERANKER_MODEL
    )

    print("\nModels loaded successfully.")

    return embedding_model, reranker


def dense_search(
    client: QdrantClient,
    embedding_model,
    query: str,
    user_id: str,
    document_id: Optional[str],
    top_k: int = 30,
) -> List[Dict]:

    query_vector = embedding_model.encode(
        query,
        normalize_embeddings=True,
    ).tolist()

    conditions = [
        FieldCondition(
            key="source_type",
            match=MatchValue(
                value="user_document"
            ),
        ),
        FieldCondition(
            key="user_id",
            match=MatchValue(
                value=user_id
            ),
        ),
    ]

    if document_id:

        conditions.append(
            FieldCondition(
                key="document_id",
                match=MatchValue(
                    value=document_id
                ),
            )
        )

    search_filter = Filter(
        must=conditions
    )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=search_filter,
        limit=top_k,
        with_payload=True,
    )

    documents = []

    for result in results.points:

        payload = result.payload or {}

        documents.append(
            {
                "point_id": str(
                    result.id
                ),
                "dense_score": float(
                    result.score
                ),
                "text": payload.get(
                    "text",
                    ""
                ),
                "document_id": payload.get(
                    "document_id"
                ),
                "document_name": payload.get(
                    "document_name"
                ),
                "user_id": payload.get(
                    "user_id"
                ),
                "page": payload.get(
                    "page"
                ),
                "chunk_id": payload.get(
                    "chunk_id"
                ),
                "chunk_index": payload.get(
                    "chunk_index"
                ),
            }
        )

    return documents


def hybrid_search(
    query: str,
    dense_results: List[Dict],
    final_k: int = 10,
) -> List[Dict]:

    if not dense_results:
        return []

    documents = [
        result["text"]
        for result in dense_results
    ]

    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    bm25 = BM25Okapi(
        tokenized_documents
    )

    query_tokens = tokenize(
        query
    )

    bm25_scores = bm25.get_scores(
        query_tokens
    )

    dense_scores = [
        result["dense_score"]
        for result in dense_results
    ]

    dense_normalized = normalize_scores(
        dense_scores
    )

    bm25_normalized = normalize_scores(
        bm25_scores.tolist()
    )

    combined = []

    for index, result in enumerate(
        dense_results
    ):

        item = dict(result)

        item["bm25_score"] = float(
            bm25_scores[index]
        )

        item["hybrid_score"] = (
            0.65 * dense_normalized[index]
            +
            0.35 * bm25_normalized[index]
        )

        combined.append(item)

    combined.sort(
        key=lambda x: x["hybrid_score"],
        reverse=True,
    )

    return combined[:final_k]


def rerank(
    reranker,
    query: str,
    documents: List[Dict],
    top_k: int = 5,
) -> List[Dict]:

    if not documents:
        return []

    pairs = [
        (
            query,
            document["text"]
        )
        for document in documents
    ]

    scores = reranker.predict(
        pairs
    )

    reranked = []

    for document, score in zip(
        documents,
        scores,
    ):

        item = dict(document)

        item["reranker_score"] = float(
            score
        )

        reranked.append(item)

    reranked.sort(
        key=lambda x: x[
            "reranker_score"
        ],
        reverse=True,
    )

    return reranked[:top_k]


def display_results(
    results: List[Dict],
):

    print()
    print_line()
    print("FINAL RERANKED RESULTS")
    print_line()

    if not results:

        print(
            "\nNo relevant documents found."
        )

        return

    for index, result in enumerate(
        results,
        start=1,
    ):

        print()
        print(
            f"RESULT #{index}"
        )

        print("-" * 80)

        print(
            f"Document: "
            f"{result.get('document_name')}"
        )

        print(
            f"Page: "
            f"{result.get('page')}"
        )

        print(
            f"Chunk: "
            f"{result.get('chunk_index')}"
        )

        print(
            f"Chunk ID: "
            f"{result.get('chunk_id')}"
        )

        print()

        print(
            f"Dense score: "
            f"{result.get('dense_score', 0):.4f}"
        )

        print(
            f"BM25 score: "
            f"{result.get('bm25_score', 0):.4f}"
        )

        print(
            f"Hybrid score: "
            f"{result.get('hybrid_score', 0):.4f}"
        )

        print(
            f"Reranker score: "
            f"{result.get('reranker_score', 0):.4f}"
        )

        print()

        print("TEXT:")

        print(
            result.get(
                "text",
                ""
            )[:1500]
        )


def test_user_isolation(
    client,
    embedding_model,
    user_id: str,
    document_id: Optional[str],
):

    print()
    print_line()
    print("TESTING USER ISOLATION")
    print_line()

    fake_user = (
        "fake_user_"
        + user_id
    )

    results = dense_search(
        client=client,
        embedding_model=embedding_model,
        query="What is this document about?",
        user_id=fake_user,
        document_id=document_id,
        top_k=5,
    )

    if results:

        print(
            "\nSECURITY TEST FAILED."
        )

        print(
            "A different user was able "
            "to retrieve this document."
        )

        return False

    print(
        "\nUSER ISOLATION PASSED."
    )

    print(
        "Different users cannot retrieve "
        "this user's document."
    )

    return True


def run_query(
    client,
    embedding_model,
    reranker,
    question: str,
    user_id: str,
    document_id: Optional[str],
):

    print()
    print_line()
    print("QUERY")
    print_line()

    print(
        f"\nQuestion:\n{question}"
    )

    print()
    print("Stage 1: Dense retrieval...")

    dense_results = dense_search(
        client=client,
        embedding_model=embedding_model,
        query=question,
        user_id=user_id,
        document_id=document_id,
        top_k=30,
    )

    print(
        f"Dense candidates: "
        f"{len(dense_results)}"
    )

    if not dense_results:

        print(
            "\nNo matching user documents "
            "were found."
        )

        return

    print(
        "\nStage 2: Hybrid retrieval..."
    )

    hybrid_results = hybrid_search(
        query=question,
        dense_results=dense_results,
        final_k=10,
    )

    print(
        f"Hybrid candidates: "
        f"{len(hybrid_results)}"
    )

    print(
        "\nStage 3: Cross-encoder reranking..."
    )

    reranked_results = rerank(
        reranker=reranker,
        query=question,
        documents=hybrid_results,
        top_k=5,
    )

    display_results(
        reranked_results
    )


def main():

    print()
    print_line()
    print("RESEARCHLENS FULL RETRIEVAL TEST")
    print_line()

    print(
        "\nThis script tests:"
    )

    print(
        "  Dense retrieval"
    )

    print(
        "  BM25 retrieval"
    )

    print(
        "  Hybrid retrieval"
    )

    print(
        "  Cross-encoder reranking"
    )

    print(
        "  User isolation"
    )

    print(
        "  Document filtering"
    )

    print()

    client = connect_qdrant()

    embedding_model, reranker = (
        load_models()
    )

    print()
    print_line()
    print("DOCUMENT SCOPE")
    print_line()

    user_id = input(
        "\nEnter your user_id: "
    ).strip()

    if not user_id:

        print(
            "User ID cannot be empty."
        )

        sys.exit(1)

    document_id = input(
        "\nEnter document_id "
        "(press Enter for all your "
        "uploaded documents): "
    ).strip()

    if not document_id:
        document_id = None

    print()
    print(
        f"User ID: {user_id}"
    )

    if document_id:

        print(
            f"Document ID: {document_id}"
        )

    else:

        print(
            "Document: ALL USER DOCUMENTS"
        )

    test_user_isolation(
        client=client,
        embedding_model=embedding_model,
        user_id=user_id,
        document_id=document_id,
    )

    print()
    print_line()
    print("INTERACTIVE QUESTION MODE")
    print_line()

    print(
        "\nEnter questions about your "
        "uploaded documents."
    )

    print(
        "Type 'exit' to stop."
    )

    while True:

        print()

        question = input(
            "Question: "
        ).strip()

        if question.lower() in {
            "exit",
            "quit",
            "q",
        }:

            break

        if not question:

            continue

        try:

            run_query(
                client=client,
                embedding_model=embedding_model,
                reranker=reranker,
                question=question,
                user_id=user_id,
                document_id=document_id,
            )

        except Exception as error:

            print()
            print(
                "ERROR:"
            )

            print(
                f"{type(error).__name__}: "
                f"{error}"
            )

    print()
    print_line()
    print("TEST COMPLETE")
    print_line()


if __name__ == "__main__":
    main()