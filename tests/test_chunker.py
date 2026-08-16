from src.ingestion.chunker import (
    DocumentChunker,
)


def test_chunker_returns_chunks():

    pages = [
        {
            "page": 1,
            "text": (
                "BERT is a transformer model. "
                "It uses bidirectional context."
            ),
        }
    ]

    chunker = DocumentChunker(
        chunk_size=800,
        chunk_overlap=120,
    )

    chunks = chunker.chunk(
        pages
    )

    assert len(chunks) > 0

    assert chunks[0]["text"]