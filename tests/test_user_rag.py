import sys
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from src.retrieval.user_search import (
    UserDocumentSearcher,
)

from src.retrieval.hybrid_search import (
    HybridSearcher,
)

from src.retrieval.reranker import (
    DocumentReranker,
)


COLLECTION_NAME = (
    "researchlens_documents"
)

QDRANT_PATH = "data/qdrant"

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


def main():

    if len(sys.argv) < 2:

        print(
            "Usage:"
        )

        print(
            "python -m tests.test_user_rag "
            "\"question\""
        )

        sys.exit(1)

    question = sys.argv[1]

    user_id = input(
        "Enter user_id: "
    ).strip()

    document_id = input(
        "Enter document_id "
        "(press Enter for all your documents): "
    ).strip()

    if not document_id:
        document_id = None

    client = QdrantClient(
        path=QDRANT_PATH
    )

    print(
        "\nLoading embedding model..."
    )

    embedding_model = (
        SentenceTransformer(
            EMBEDDING_MODEL
        )
    )

    dense_searcher = (
        UserDocumentSearcher(
            qdrant_client=client,
            embedding_model=embedding_model,
            collection_name=COLLECTION_NAME,
        )
    )

    hybrid_searcher = (
        HybridSearcher(
            dense_searcher
        )
    )

    print(
        "\nRunning hybrid retrieval..."
    )

    results = hybrid_searcher.search(
        query=question,
        user_id=user_id,
        document_id=document_id,
        dense_k=30,
        final_k=10,
    )

    if not results:

        print(
            "\nNo documents found."
        )

        return

    print(
        f"\nHybrid candidates: "
        f"{len(results)}"
    )

    for i, result in enumerate(
        results,
        start=1,
    ):

        print(
            f"\n{'-' * 60}"
        )

        print(
            f"Candidate {i}"
        )

        print(
            f"Document: "
            f"{result['document_name']}"
        )

        print(
            f"Page: "
            f"{result['page']}"
        )

        print(
            f"Dense: "
            f"{result['dense_score']:.4f}"
        )

        print(
            f"BM25: "
            f"{result['bm25_score']:.4f}"
        )

        print(
            f"Hybrid: "
            f"{result['hybrid_score']:.4f}"
        )

        print(
            result["text"][:500]
        )

    print(
        "\nLoading reranker..."
    )

    reranker = DocumentReranker()

    reranked = reranker.rerank(
        query=question,
        documents=results,
        top_k=5,
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RERANKED RESULTS"
    )

    print(
        "=" * 70
    )

    for i, result in enumerate(
        reranked,
        start=1,
    ):

        print(
            f"\n[{i}] "
            f"Reranker score: "
            f"{result['reranker_score']:.4f}"
        )

        print(
            f"Document: "
            f"{result['document_name']}"
        )

        print(
            f"Page: "
            f"{result['page']}"
        )

        print(
            f"Chunk: "
            f"{result['chunk_index']}"
        )

        print(
            result["text"][:700]
        )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RETRIEVAL PIPELINE COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()