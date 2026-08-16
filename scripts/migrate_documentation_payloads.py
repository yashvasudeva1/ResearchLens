"""Mark already-indexed official-documentation vectors as shared."""
from qdrant_client.models import Filter
from src.core.config import get_settings
from src.core.qdrant import get_qdrant_client


def main() -> None:
    settings = get_settings()
    client = get_qdrant_client()
    offset = None
    updated = 0
    while True:
        points, offset = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=Filter(), offset=offset, limit=256,
            with_payload=True, with_vectors=False,
        )
        point_ids = [
            point.id for point in points
            if point.payload and point.payload.get("library")
            and point.payload.get("source_type") != "official_documentation"
        ]
        if point_ids:
            client.set_payload(
                collection_name=settings.qdrant_collection,
                payload={"source_type": "official_documentation"},
                points=point_ids, wait=True,
            )
            updated += len(point_ids)
        if offset is None:
            break
    print(f"Marked {updated} official-documentation vectors as shared.")


if __name__ == "__main__":
    main()