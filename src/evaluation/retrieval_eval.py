from src.retrieval.dense_retriever import DenseRetriever
from dotenv import load_dotenv
load_dotenv()


EMBEDDING_MODEL = (
    "BAAI/bge-small-en-v1.5"
)

COLLECTION_NAME = (
    "researchlens_documents"
)

QDRANT_PATH = (
    "data/qdrant"
)


TEST_QUERIES = [

    {
        "query": "How does pandas handle missing values?",
        "expected_library": "pandas",
    },

    {
        "query": "How do I create a NumPy array?",
        "expected_library": "NumPy",
    },

    {
        "query": "How does RandomForestClassifier work?",
        "expected_library": "scikit-learn",
    },

    {
        "query": "How do I create a plot in Matplotlib?",
        "expected_library": "Matplotlib",
    },

    {
        "query": "How does PyTorch autograd work?",
        "expected_library": "PyTorch",
    },

    {
        "query": "How does scipy optimize functions?",
        "expected_library": "SciPy",
    },
]


def evaluate_query(
    retriever,
    test_case,
):

    query = test_case[
        "query"
    ]

    expected_library = test_case[
        "expected_library"
    ]

    results = retriever.search(
        query=query,
        top_k=5,
    )

    if not results:

        return {
            "query": query,
            "expected_library": expected_library,
            "hit_at_1": 0,
            "hit_at_3": 0,
            "hit_at_5": 0,
            "top_score": 0.0,
        }

    libraries = [
        result["library"]
        for result in results
    ]

    hit_at_1 = int(
        expected_library
        == libraries[0]
    )

    hit_at_3 = int(
        expected_library
        in libraries[:3]
    )

    hit_at_5 = int(
        expected_library
        in libraries[:5]
    )

    return {
        "query": query,

        "expected_library":
            expected_library,

        "hit_at_1":
            hit_at_1,

        "hit_at_3":
            hit_at_3,

        "hit_at_5":
            hit_at_5,

        "top_score":
            results[0]["score"],
    }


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

    results = []

    print()
    print("=" * 80)
    print("ResearchLens Retrieval Evaluation")
    print("=" * 80)

    for test_case in TEST_QUERIES:

        result = evaluate_query(
            retriever,
            test_case
        )

        results.append(
            result
        )

        print()
        print(
            f"Query: "
            f"{result['query']}"
        )

        print(
            f"Expected: "
            f"{result['expected_library']}"
        )

        print(
            f"Hit@1: "
            f"{result['hit_at_1']}"
        )

        print(
            f"Hit@3: "
            f"{result['hit_at_3']}"
        )

        print(
            f"Hit@5: "
            f"{result['hit_at_5']}"
        )

        print(
            f"Top score: "
            f"{result['top_score']:.4f}"
        )

    total = len(results)

    hit1 = sum(
        result["hit_at_1"]
        for result in results
    )

    hit3 = sum(
        result["hit_at_3"]
        for result in results
    )

    hit5 = sum(
        result["hit_at_5"]
        for result in results
    )

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(
        f"Queries: {total}"
    )

    print(
        f"Hit@1: "
        f"{hit1 / total:.2%}"
    )

    print(
        f"Hit@3: "
        f"{hit3 / total:.2%}"
    )

    print(
        f"Hit@5: "
        f"{hit5 / total:.2%}"
    )


if __name__ == "__main__":
    main()