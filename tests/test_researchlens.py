import sys
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from sentence_transformers import SentenceTransformer

from src.ingestion.document_parser import DocumentParser
from src.ingestion.chunker import DocumentChunker


COLLECTION_NAME = "researchlens_documents"
QDRANT_PATH = "data/qdrant"

TEST_USER_ID = "test_user_001"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_success(message):
    print(f"[PASS] {message}")


def print_failure(message):
    print(f"[FAIL] {message}")


def connect_qdrant():
    print_header("1. QDRANT CONNECTION")

    client = QdrantClient(path=QDRANT_PATH)

    collections = client.get_collections()

    names = [
        collection.name
        for collection in collections.collections
    ]

    print(f"Collections: {names}")

    if COLLECTION_NAME not in names:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' was not found."
        )

    print_success(
        f"Connected to Qdrant and found '{COLLECTION_NAME}'."
    )

    return client


def inspect_collection(client):
    print_header("2. QDRANT COLLECTION")

    collection = client.get_collection(
        COLLECTION_NAME
    )

    print(f"Points: {collection.points_count}")

    print(
        f"Vector configuration: "
        f"{collection.config.params.vectors}"
    )

    vectors = collection.config.params.vectors

    if hasattr(vectors, "size"):
        dimension = vectors.size
    else:
        dimension = None

    print(f"Vector dimension: {dimension}")

    return dimension


def load_embedding_model(expected_dimension):
    print_header("3. EMBEDDING MODEL")

    print(f"Loading: {EMBEDDING_MODEL}")

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    test_embedding = model.encode(
        "ResearchLens embedding test",
        normalize_embeddings=True,
    )

    actual_dimension = len(test_embedding)

    print(
        f"Model vector dimension: "
        f"{actual_dimension}"
    )

    if (
        expected_dimension is not None
        and actual_dimension != expected_dimension
    ):
        raise RuntimeError(
            "\nEmbedding dimension mismatch.\n\n"
            f"Qdrant collection: {expected_dimension}\n"
            f"Current model:      {actual_dimension}\n\n"
            "Use the same embedding model that was "
            "used to create the Qdrant collection."
        )

    print_success(
        "Embedding dimension is compatible "
        "with Qdrant."
    )

    return model


def parse_document(file_path):
    print_header("4. DOCUMENT PARSING")

    parser = DocumentParser()

    pages = parser.parse(
        str(file_path)
    )

    if not pages:
        raise RuntimeError(
            "No readable content was extracted."
        )

    print(
        f"Pages/sections extracted: "
        f"{len(pages)}"
    )

    for page in pages[:3]:

        page_number = page.get("page")

        text_preview = (
            page.get("text", "")
            .replace("\n", " ")
            [:200]
        )

        print(
            f"\nPage {page_number}: "
            f"{text_preview}..."
        )

    print_success(
        "Document parsing successful."
    )

    return pages


def create_chunks(pages):
    print_header("5. CHUNKING")

    chunker = DocumentChunker(
        chunk_size=800,
        chunk_overlap=120,
    )

    chunks = chunker.chunk(pages)

    if not chunks:
        raise RuntimeError(
            "No chunks were generated."
        )

    print(
        f"Total chunks: {len(chunks)}"
    )

    print(
        "\nFirst chunk:\n"
        + "-" * 50
    )

    print(
        chunks[0]["text"][:1000]
    )

    print_success(
        "Chunking successful."
    )

    return chunks


def ingest_document(
    client,
    model,
    chunks,
    document_name,
):
    print_header("6. USER DOCUMENT INGESTION")

    document_id = str(
        uuid.uuid4()
    )

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print(
        f"Generating embeddings for "
        f"{len(texts)} chunks..."
    )

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    points = []

    for index, (
        chunk,
        embedding
    ) in enumerate(
        zip(chunks, embeddings)
    ):

        point_id = str(
            uuid.uuid4()
        )

        payload = {
            "document_id": document_id,
            "document_name": document_name,
            "source_type": "user_document",
            "user_id": TEST_USER_ID,
            "chunk_id": f"{document_id}_{index}",
            "chunk_index": index,
            "page": chunk.get("page"),
            "text": chunk["text"],
        }

        points.append(
            PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload=payload,
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )

    print(
        f"Document ID: {document_id}"
    )

    print(
        f"User ID: {TEST_USER_ID}"
    )

    print(
        f"Chunks inserted: {len(points)}"
    )

    print_success(
        "User document successfully indexed."
    )

    return document_id


def search_document(
    client,
    model,
    question,
    user_id,
    document_id=None,
    top_k=5,
):
    query_embedding = model.encode(
        question,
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

    if document_id is not None:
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
        query=query_embedding,
        query_filter=search_filter,
        limit=top_k,
        with_payload=True,
    )

    return results.points


def test_retrieval(
    client,
    model,
    document_id,
):
    print_header("7. USER DOCUMENT RETRIEVAL")

    question = input(
        "\nEnter a question about the uploaded "
        "document: "
    ).strip()

    if not question:
        question = (
            "What is the main topic discussed "
            "in this document?"
        )

    print(
        f"\nQuestion: {question}"
    )

    results = search_document(
        client=client,
        model=model,
        question=question,
        user_id=TEST_USER_ID,
        document_id=document_id,
        top_k=5,
    )

    if not results:
        raise RuntimeError(
            "No results were retrieved."
        )

    print(
        f"\nRetrieved {len(results)} chunks:"
    )

    for index, result in enumerate(
        results,
        start=1,
    ):

        payload = result.payload or {}

        print(
            f"\n[{index}] "
            f"Score: {result.score:.4f}"
        )

        print(
            f"Document: "
            f"{payload.get('document_name')}"
        )

        print(
            f"Page: "
            f"{payload.get('page')}"
        )

        print(
            f"Chunk: "
            f"{payload.get('chunk_index')}"
        )

        print(
            f"Text:\n"
            f"{payload.get('text', '')[:500]}"
        )

    print_success(
        "User-document retrieval successful."
    )

    return results


def test_user_isolation(
    client,
    model,
    document_id,
):
    print_header("8. USER ISOLATION")

    question = (
        "What is the main topic "
        "of this document?"
    )

    fake_user = (
        f"fake_user_{uuid.uuid4().hex[:8]}"
    )

    results = search_document(
        client=client,
        model=model,
        question=question,
        user_id=fake_user,
        document_id=document_id,
        top_k=5,
    )

    if results:
        raise RuntimeError(
            "SECURITY FAILURE: another user "
            "was able to retrieve this document."
        )

    print_success(
        "User isolation works."
    )


def test_document_filter(
    client,
    model,
    document_id,
):
    print_header("9. DOCUMENT FILTER")

    question = (
        "What is this document about?"
    )

    results = search_document(
        client=client,
        model=model,
        question=question,
        user_id=TEST_USER_ID,
        document_id=document_id,
        top_k=5,
    )

    if not results:
        raise RuntimeError(
            "No results returned for "
            "document filter test."
        )

    for result in results:

        retrieved_document_id = (
            result.payload.get(
                "document_id"
            )
        )

        if retrieved_document_id != document_id:

            raise RuntimeError(
                "Document filtering failed."
            )

    print_success(
        "Document-level filtering works."
    )


def main():

    print_header(
        "RESEARCHLENS USER DOCUMENT RAG TEST"
    )

    print(
        f"Test user: {TEST_USER_ID}"
    )

    if len(sys.argv) < 2:

        print(
            "\nUsage:"
        )

        print(
            "python -m tests.test_researchlens "
            "test.pdf"
        )

        sys.exit(1)

    file_path = Path(
        sys.argv[1]
    )

    if not file_path.exists():

        print_failure(
            f"File not found: {file_path}"
        )

        sys.exit(1)

    try:

        client = connect_qdrant()

        dimension = inspect_collection(
            client
        )

        model = load_embedding_model(
            dimension
        )

        pages = parse_document(
            file_path
        )

        chunks = create_chunks(
            pages
        )

        document_id = ingest_document(
            client=client,
            model=model,
            chunks=chunks,
            document_name=file_path.name,
        )

        test_retrieval(
            client=client,
            model=model,
            document_id=document_id,
        )

        test_user_isolation(
            client=client,
            model=model,
            document_id=document_id,
        )

        test_document_filter(
            client=client,
            model=model,
            document_id=document_id,
        )

        print_header(
            "ALL TESTS PASSED"
        )

        print(
            "ResearchLens user-document "
            "pipeline is working."
        )

        print(
            "\nIMPORTANT:"
        )

        print(
            f"User ID: {TEST_USER_ID}"
        )

        print(
            f"Document ID: {document_id}"
        )

        print(
            "\nThe test document was NOT deleted."
        )

        print(
            "You can now use these IDs with:"
        )

        print(
            "python -m tests.test_full_retrieval"
        )

    except Exception as e:

        print_header(
            "TEST FAILED"
        )

        print(
            f"{type(e).__name__}: {e}"
        )

        sys.exit(1)


if __name__ == "__main__":
    main()