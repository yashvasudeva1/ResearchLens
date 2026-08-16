import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import mlflow
import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv()

# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("data/raw")

COLLECTION_NAME = "researchlens_documents"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Development chunking configuration.
# These values should later be evaluated systematically.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

EMBEDDING_BATCH_SIZE = 32
QDRANT_BATCH_SIZE = 64

MLFLOW_EXPERIMENT = "ResearchLens-Embedding-Indexing"

# Local Qdrant storage during development.
#
# Later this can point to a Qdrant server/cloud instance
# through the QDRANT_URL environment variable.
QDRANT_PATH = "data/qdrant"

# Discover documentation dynamically from data/raw/ rather than using a
# hard-coded library allowlist. Only non-empty documents.jsonl files are used.
LIBRARIES = None


# ============================================================
# Embedding model
# ============================================================

def load_embedding_model():

    print()
    print("=" * 70)
    print("Loading embedding model")
    print("=" * 70)

    print(
        f"Model: {EMBEDDING_MODEL}"
    )

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    dimension = model.get_embedding_dimension()

    print(
        f"Embedding dimension: {dimension}"
    )

    return model


# ============================================================
# Qdrant
# ============================================================

def create_qdrant_client():

    qdrant_url = os.getenv(
        "QDRANT_URL"
    )

    if qdrant_url:

        print(
            f"Connecting to Qdrant: {qdrant_url}"
        )

        return QdrantClient(
            url=qdrant_url
        )

    print(
        f"Using local Qdrant storage: {QDRANT_PATH}"
    )

    return QdrantClient(
        path=QDRANT_PATH
    )


def create_collection(client, dimension):
    """Create the documentation collection without deleting user uploads."""
    existing = {collection.name for collection in client.get_collections().collections}
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )
        print(f"Created collection: {COLLECTION_NAME}")
        return

    # Documentation chunks are deterministic and are rebuilt as a set. Deleting
    # only this shared corpus keeps every user_document point intact.
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.Filter(
            must=[models.FieldCondition(
                key="source_type",
                match=models.MatchValue(value="official_documentation"),
            )]
        ),
        wait=True,
    )
    print("Cleared existing shared documentation vectors; user uploads were preserved.")

# ============================================================
# Load documents
# ============================================================

def discover_libraries():
    """Return every data/raw/<library> directory containing non-empty JSONL."""
    if not DATA_DIR.exists():
        raise RuntimeError(
            f"Documentation directory does not exist: {DATA_DIR.resolve()}"
        )

    libraries = []
    for library_dir in sorted(DATA_DIR.iterdir()):
        if not library_dir.is_dir():
            continue
        file_path = library_dir / "documents.jsonl"
        if file_path.exists() and file_path.stat().st_size > 0:
            libraries.append(library_dir.name)
    return libraries


def load_documents():
    """Load every successfully crawled, non-empty documentation JSONL file."""

    documents = []

    print()
    print("=" * 70)
    print("Loading documentation")
    print("=" * 70)

    libraries = discover_libraries()
    print(
        f"Discovered {len(libraries):,} libraries with non-empty "
        "documents.jsonl files."
    )

    if not libraries:
        raise RuntimeError(
            f"No documentation files found under {DATA_DIR.resolve()}"
        )

    loaded_libraries = 0
    skipped_documents = 0
    invalid_lines = 0

    for library in libraries:
        file_path = DATA_DIR / library / "documents.jsonl"
        print(f"Loading {library}")

        library_count = 0

        with open(file_path, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    document = json.loads(line)
                except json.JSONDecodeError as error:
                    invalid_lines += 1
                    print(
                        f"  Invalid JSON in {file_path}:{line_number}: {error}"
                    )
                    continue

                if not isinstance(document, dict):
                    skipped_documents += 1
                    continue

                content = str(document.get("content") or "").strip()
                sections = document.get("sections") or []
                has_section_content = any(
                    isinstance(section, dict)
                    and str(section.get("content") or "").strip()
                    for section in sections
                )

                if not content and not has_section_content:
                    skipped_documents += 1
                    continue

                # Repair metadata if older crawler records are incomplete.
                document.setdefault("library", library)
                document.setdefault("library_id", library)

                if not document.get("document_id"):
                    raw_identifier = (
                        f"{library}|"
                        f"{document.get('url', '')}|"
                        f"{document.get('title', '')}"
                    )
                    document["document_id"] = hashlib.sha256(
                        raw_identifier.encode("utf-8")
                    ).hexdigest()

                document.setdefault("url", "")

                documents.append(document)
                library_count += 1

        if library_count:
            loaded_libraries += 1

        print(f"  Loaded {library_count:,} documents")

    print()
    print(f"Libraries loaded: {loaded_libraries:,}/{len(libraries):,}")
    print(f"Documents loaded: {len(documents):,}")

    if skipped_documents:
        print(f"Skipped empty/malformed documents: {skipped_documents:,}")
    if invalid_lines:
        print(f"Invalid JSON lines skipped: {invalid_lines:,}")

    return documents


# ============================================================
# Text chunking
# ============================================================

def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    words = text.split()

    if not words:
        return []

    if overlap >= chunk_size:

        raise ValueError(
            "CHUNK_OVERLAP must be smaller "
            "than CHUNK_SIZE."
        )

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk = " ".join(
            words[start:end]
        )

        if chunk.strip():

            chunks.append(
                chunk.strip()
            )

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def create_chunks(document):

    chunks = []

    sections = document.get(
        "sections",
        []
    )

    # Prefer the section structure generated
    # by the documentation crawler.
    if sections:

        for section_index, section in enumerate(
            sections
        ):

            section_content = section.get(
                "content",
                ""
            )

            section_heading = section.get(
                "heading",
                ""
            )

            if not section_content:
                continue

            section_chunks = split_text(
                section_content
            )

            for chunk_index, text in enumerate(
                section_chunks
            ):

                chunks.append(
                    build_chunk(
                        document=document,
                        text=text,
                        section=section_heading,
                        section_index=section_index,
                        chunk_index=chunk_index,
                    )
                )

    else:

        # Fallback for documents where the crawler
        # did not extract section information.
        page_chunks = split_text(
            document.get(
                "content",
                ""
            )
        )

        for chunk_index, text in enumerate(
            page_chunks
        ):

            chunks.append(
                build_chunk(
                    document=document,
                    text=text,
                    section="",
                    section_index=0,
                    chunk_index=chunk_index,
                )
            )

    return chunks


def build_chunk(
    document,
    text,
    section,
    section_index,
    chunk_index
):
    """
    Build a deterministic chunk record.

    UUID5 is used because Qdrant requires point IDs to be
    integers or valid UUIDs.

    UUID5 also means the same chunk receives the same ID
    every time the indexing pipeline is run.
    """

    raw_id = (
        f"{document['document_id']}:"
        f"{section_index}:"
        f"{chunk_index}"
    )

    chunk_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            raw_id
        )
    )

    return {
        "chunk_id": chunk_id,

        "document_id": document[
            "document_id"
        ],

        "library": document[
            "library"
        ],

        "library_id": document[
            "library_id"
        ],

        "title": document.get(
            "title",
            ""
        ),

        "url": document[
            "url"
        ],

        "section": section,

        "section_index": section_index,

        "chunk_index": chunk_index,

        "text": text,
    }


def build_chunks(documents):

    all_chunks = []

    for document in documents:

        document_chunks = create_chunks(
            document
        )

        all_chunks.extend(
            document_chunks
        )

    return all_chunks


# ============================================================
# Embeddings
# ============================================================

def generate_embeddings(
    model,
    chunks
):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print()
    print("=" * 70)
    print(
        f"Generating embeddings for "
        f"{len(texts):,} chunks"
    )
    print("=" * 70)

    start_time = time.time()

    embeddings = model.encode(
        texts,

        batch_size=EMBEDDING_BATCH_SIZE,

        show_progress_bar=True,

        normalize_embeddings=True,

        convert_to_numpy=True,
    )

    elapsed = (
        time.time()
        - start_time
    )

    print(
        f"Embedding generation took "
        f"{elapsed:.2f} seconds"
    )

    return embeddings, elapsed


# ============================================================
# Store vectors in Qdrant
# ============================================================

def store_embeddings(
    client,
    chunks,
    embeddings
):

    total = len(chunks)

    print()
    print("=" * 70)
    print(
        f"Uploading {total:,} vectors to Qdrant"
    )
    print("=" * 70)

    if len(embeddings) != total:

        raise RuntimeError(
            f"Embedding count mismatch. "
            f"Chunks={total}, "
            f"Embeddings={len(embeddings)}"
        )

    start_time = time.time()

    for start in range(
        0,
        total,
        QDRANT_BATCH_SIZE
    ):

        end = min(
            start + QDRANT_BATCH_SIZE,
            total
        )

        batch_chunks = chunks[
            start:end
        ]

        batch_embeddings = embeddings[
            start:end
        ]

        points = []

        for chunk, embedding in zip(
            batch_chunks,
            batch_embeddings
        ):

            points.append(
                models.PointStruct(

                    # IMPORTANT:
                    # This is now a valid UUID.
                    id=chunk["chunk_id"],

                    # Dense embedding vector.
                    vector=embedding.tolist(),

                    # Metadata used later for
                    # citations and filtering.
                    payload={
                        "source_type": "official_documentation",

                        "text": chunk[
                            "text"
                        ],

                        "library": chunk[
                            "library"
                        ],

                        "library_id": chunk[
                            "library_id"
                        ],

                        "document_id": chunk[
                            "document_id"
                        ],

                        "title": chunk[
                            "title"
                        ],

                        "url": chunk[
                            "url"
                        ],

                        "section": chunk[
                            "section"
                        ],

                        "section_index": chunk[
                            "section_index"
                        ],

                        "chunk_index": chunk[
                            "chunk_index"
                        ],
                    },
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,

            points=points,

            wait=True,
        )

        print(
            f"Uploaded "
            f"{end:,}/{total:,}"
        )

    elapsed = (
        time.time()
        - start_time
    )

    print(
        f"Qdrant upload took "
        f"{elapsed:.2f} seconds"
    )

    return elapsed


# ============================================================
# Statistics
# ============================================================

def calculate_statistics(
    documents,
    chunks,
    embeddings
):

    library_document_counts = {}

    library_chunk_counts = {}

    for document in documents:

        library = document[
            "library"
        ]

        library_document_counts[
            library
        ] = (
            library_document_counts.get(
                library,
                0
            ) + 1
        )

    for chunk in chunks:

        library = chunk[
            "library"
        ]

        library_chunk_counts[
            library
        ] = (
            library_chunk_counts.get(
                library,
                0
            ) + 1
        )

    return {

        "documents":
            len(documents),

        "chunks":
            len(chunks),

        "embedding_dimension":
            int(
                embeddings.shape[1]
            ),

        "embedding_mean":
            float(
                np.mean(embeddings)
            ),

        "embedding_std":
            float(
                np.std(embeddings)
            ),

        "library_documents":
            library_document_counts,

        "library_chunks":
            library_chunk_counts,
    }


# ============================================================
# MLflow
# ============================================================

def configure_mlflow():

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT
    )


def log_run(
    statistics,
    embedding_time,
    upload_time,
):

    # --------------------------------------------------------
    # Parameters
    # --------------------------------------------------------

    mlflow.log_params({

        "embedding_model":
            EMBEDDING_MODEL,

        "chunk_size":
            CHUNK_SIZE,

        "chunk_overlap":
            CHUNK_OVERLAP,

        "embedding_batch_size":
            EMBEDDING_BATCH_SIZE,

        "qdrant_batch_size":
            QDRANT_BATCH_SIZE,

        "vector_database":
            "Qdrant",

        "distance_metric":
            "cosine",

        "collection":
            COLLECTION_NAME,

        "libraries":
            ",".join(sorted(statistics["library_documents"].keys())),

        "libraries_indexed":
            len(statistics["library_documents"]),
    })

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mlflow.log_metrics({

        "libraries_indexed":
            len(
                statistics["library_documents"]
            ),

        "documents":
            statistics[
                "documents"
            ],

        "chunks":
            statistics[
                "chunks"
            ],

        "embedding_dimension":
            statistics[
                "embedding_dimension"
            ],

        "embedding_time_seconds":
            embedding_time,

        "qdrant_upload_time_seconds":
            upload_time,

        "total_processing_time_seconds":
            embedding_time +
            upload_time,
    })

    # --------------------------------------------------------
    # Tags
    # --------------------------------------------------------

    mlflow.set_tags({

        "project":
            "ResearchLens",

        "pipeline":
            "documentation_embedding",

        "embedding_model":
            EMBEDDING_MODEL,

        "vector_database":
            "Qdrant",

        "index_type":
            "dense_vector",

        "corpus_discovery":
            "dynamic_data_raw",

        "distance_metric":
            "cosine",
    })

    # --------------------------------------------------------
    # Statistics artifact
    # --------------------------------------------------------

    stats_path = (
        Path("data")
        / "embedding_run_stats.json"
    )

    stats_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        stats_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            statistics,
            file,
            indent=2,
            ensure_ascii=False
        )

    mlflow.log_artifact(
        str(stats_path)
    )


# ============================================================
# Main
# ============================================================

def main():

    pipeline_start = time.time()

    # --------------------------------------------------------
    # MLflow
    # --------------------------------------------------------

    configure_mlflow()

    # --------------------------------------------------------
    # Embedding model
    # --------------------------------------------------------

    model = load_embedding_model()

    dimension = (
        model.get_embedding_dimension()
    )

    # --------------------------------------------------------
    # Qdrant
    # --------------------------------------------------------

    client = create_qdrant_client()

    create_collection(
        client,
        dimension
    )

    # --------------------------------------------------------
    # Documents
    # --------------------------------------------------------

    documents = load_documents()

    print()
    print(
        f"Documents loaded: "
        f"{len(documents):,}"
    )

    if not documents:

        raise RuntimeError(
            "No documents were loaded. "
            "Check data/raw/"
        )

    # --------------------------------------------------------
    # Chunking
    # --------------------------------------------------------

    chunks = build_chunks(
        documents
    )

    print(
        f"Chunks created: "
        f"{len(chunks):,}"
    )

    if not chunks:

        raise RuntimeError(
            "No chunks were created."
        )

    # --------------------------------------------------------
    # MLflow run
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name="documentation-indexing"
    ):

        # ----------------------------------------------------
        # Generate embeddings
        # ----------------------------------------------------

        embeddings, embedding_time = (
            generate_embeddings(
                model,
                chunks
            )
        )

        # ----------------------------------------------------
        # Validate embeddings
        # ----------------------------------------------------

        if embeddings.ndim != 2:

            raise RuntimeError(
                f"Expected a 2D embedding matrix. "
                f"Got shape: {embeddings.shape}"
            )

        if embeddings.shape[0] != len(chunks):

            raise RuntimeError(
                f"Embedding/chunk mismatch: "
                f"{embeddings.shape[0]} embeddings "
                f"for {len(chunks)} chunks."
            )

        if embeddings.shape[1] != dimension:

            raise RuntimeError(
                f"Embedding dimension mismatch: "
                f"expected {dimension}, "
                f"got {embeddings.shape[1]}"
            )

        # ----------------------------------------------------
        # Upload vectors
        # ----------------------------------------------------

        upload_time = store_embeddings(
            client,
            chunks,
            embeddings
        )

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        statistics = calculate_statistics(
            documents,
            chunks,
            embeddings
        )

        # ----------------------------------------------------
        # MLflow logging
        # ----------------------------------------------------

        log_run(
            statistics,
            embedding_time,
            upload_time,
        )

        total_time = (
            time.time()
            - pipeline_start
        )

        mlflow.log_metric(
            "total_runtime_seconds",
            total_time
        )

        # ----------------------------------------------------
        # Final output
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("INDEXING COMPLETE")
        print("=" * 70)

        print(
            f"Libraries indexed: "
            f"{len(statistics['library_documents']):,}"
        )

        print(
            f"Documents: "
            f"{statistics['documents']:,}"
        )

        print(
            f"Chunks: "
            f"{statistics['chunks']:,}"
        )

        print(
            f"Embedding dimension: "
            f"{statistics['embedding_dimension']}"
        )

        print(
            f"Embedding time: "
            f"{embedding_time:.2f}s"
        )

        print(
            f"Qdrant upload time: "
            f"{upload_time:.2f}s"
        )

        print(
            f"Total runtime: "
            f"{total_time:.2f}s"
        )

        print(
            f"Qdrant collection: "
            f"{COLLECTION_NAME}"
        )

        print(
            f"MLflow experiment: "
            f"{MLFLOW_EXPERIMENT}"
        )


if __name__ == "__main__":
    main()