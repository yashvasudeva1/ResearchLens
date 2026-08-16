from src.retrieval.dense_retriever import DenseRetriever
from dotenv import load_dotenv
load_dotenv()

# ============================================================
# Configuration
# ============================================================

EMBEDDING_MODEL = (
    "BAAI/bge-small-en-v1.5"
)

COLLECTION_NAME = (
    "researchlens_documents"
)

QDRANT_PATH = (
    "data/qdrant"
)

TOP_K = 5


# ============================================================
# Formatting
# ============================================================

def print_result(result):

    print()
    print("=" * 80)

    print(
        f"RESULT #{result['rank']}"
    )

    print(
        f"Score: "
        f"{result['score']:.4f}"
    )

    print(
        f"Library: "
        f"{result['library']}"
    )

    print(
        f"Title: "
        f"{result['title']}"
    )

    if result["section"]:

        print(
            f"Section: "
            f"{result['section']}"
        )

    print(
        f"URL: "
        f"{result['url']}"
    )

    print("-" * 80)

    print(
        result["text"]
    )


def print_results(
    query,
    results
):

    print()
    print("=" * 80)
    print("RESEARCHLENS RETRIEVAL")
    print("=" * 80)

    print(
        f"Query: {query}"
    )

    print(
        f"Results: {len(results)}"
    )

    if not results:

        print()
        print(
            "No relevant documents found."
        )

        return

    for result in results:

        print_result(
            result
        )

    print()
    print("=" * 80)


# ============================================================
# Interactive search
# ============================================================

def main():

    retriever = DenseRetriever(

        embedding_model=(
            EMBEDDING_MODEL
        ),

        collection_name=(
            COLLECTION_NAME
        ),

        qdrant_path=(
            QDRANT_PATH
        ),
    )

    print()
    print("=" * 80)
    print("ResearchLens Search")
    print("=" * 80)

    print(
        "Type a question to search the "
        "documentation."
    )

    print(
        "Type 'exit' to quit."
    )

    while True:

        print()

        query = input(
            "Query > "
        ).strip()

        if query.lower() in {
            "exit",
            "quit",
        }:

            print(
                "Exiting ResearchLens."
            )

            break

        if not query:

            continue

        try:

            results = retriever.search(
                query=query,
                top_k=TOP_K,
            )

            print_results(
                query,
                results
            )

        except Exception as error:

            print()
            print(
                f"Search failed: {error}"
            )


if __name__ == "__main__":
    main()