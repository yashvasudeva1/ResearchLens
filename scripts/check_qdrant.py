from qdrant_client import QdrantClient

from src.core.config import get_settings


settings = get_settings()


def main():

    client = QdrantClient(
        path=settings.qdrant_path
    )

    collections = (
        client.get_collections()
    )

    print(
        "Collections:"
    )

    for collection in (
        collections.collections
    ):

        print(
            f"- {collection.name}"
        )

    collection = client.get_collection(
        settings.qdrant_collection
    )

    print()
    print(
        f"Collection: "
        f"{settings.qdrant_collection}"
    )

    print(
        f"Points: "
        f"{collection.points_count}"
    )

    print(
        f"Vectors: "
        f"{collection.config.params.vectors}"
    )


if __name__ == "__main__":
    main()