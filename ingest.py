from pathlib import Path
import argparse
import json

import chromadb
import ollama


# ============================================================
# Configuration
# ============================================================

CONFIG_DIR = Path(
    "law-rag/schema/dataset-configs"
)

CANONICAL_ROOT = Path(
    "law-rag/data/canonical"
)

CHUNKS_ROOT = Path(
    "law-rag/data/chunks"
)

CHROMA_PATH = "law-rag/chroma_db"

COLLECTION_NAME = (
    "vakilam_legal_current_v1"
)

EMBEDDING_MODEL = (
    "qwen3-embedding:0.6b"
)


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Ingest current legal chunks "
            "into the Vakilam multi-law "
            "Chroma collection."
        )
    )

    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Dataset config name without "
            ".json, for example: family-law"
        ),
    )

    return parser.parse_args()


# ============================================================
# Dataset config
# ============================================================

def load_config(config_name):
    config_path = (
        CONFIG_DIR
        / f"{config_name}.json"
    )

    if not config_path.exists():
        raise FileNotFoundError(
            "Dataset config does not exist: "
            f"{config_path}"
        )

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def derive_chunks_path(
    canonical_path,
):
    try:
        relative_path = (
            canonical_path.relative_to(
                CANONICAL_ROOT
            )
        )

    except ValueError as exc:
        raise ValueError(
            "Canonical dataset must be "
            f"under {CANONICAL_ROOT}"
        ) from exc

    filename = (
        relative_path.stem
        .removesuffix("-canonical")
        + "-chunks.json"
    )

    return (
        CHUNKS_ROOT
        / relative_path.parent
        / filename
    )


# ============================================================
# Metadata
# ============================================================

def safe_metadata_value(value):
    """
    Chroma metadata values cannot be None.

    Preserve optional values as empty strings.
    """

    if value is None:
        return ""

    if isinstance(
        value,
        (str, int, float, bool),
    ):
        return value

    return str(value)


def build_metadata(chunk):
    metadata = {
        "document_id": (
            chunk["document_id"]
        ),

        "law_id": (
            chunk["law_id"]
        ),

        "law_name": (
            chunk["law_name"]
        ),

        "category": (
            chunk["category"]
        ),

        "article": (
            chunk["article"]
        ),

        "article_suffix": (
            chunk.get(
                "article_suffix"
            )
        ),

        "article_label": (
            chunk["article_label"]
        ),

        "article_key": (
            chunk["article_key"]
        ),

        "version": (
            chunk.get(
                "version"
            )
        ),

        "version_type": (
            chunk.get(
                "version_type"
            )
        ),

        "version_date": (
            chunk.get(
                "version_date"
            )
        ),

        "status": (
            chunk["status"]
        ),

        "source": (
            chunk["source"]
        ),

        "chunk_index": (
            chunk["chunk_index"]
        ),

        "chunk_count": (
            chunk["chunk_count"]
        ),
    }

    return {
        key: safe_metadata_value(
            value
        )
        for key, value
        in metadata.items()
    }


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    config = load_config(
        args.config
    )

    canonical_path = Path(
        config["source"]["canonical"]
    )

    chunks_path = derive_chunks_path(
        canonical_path
    )

    if not chunks_path.exists():
        raise FileNotFoundError(
            "Chunked dataset does not exist: "
            f"{chunks_path}"
        )

    print(
        f"Loading chunks: {chunks_path}"
    )

    with chunks_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        all_chunks = json.load(file)

    # --------------------------------------------------------
    # Current law only
    # --------------------------------------------------------

    chunks = [
        chunk
        for chunk in all_chunks
        if chunk.get("status")
        == "current"
    ]

    skipped = (
        len(all_chunks)
        - len(chunks)
    )

    print(
        f"Total chunks in dataset: "
        f"{len(all_chunks)}"
    )

    print(
        f"Current chunks selected: "
        f"{len(chunks)}"
    )

    print(
        f"Historical/repealed skipped: "
        f"{skipped}"
    )

    if not chunks:
        raise ValueError(
            "No current chunks found."
        )

    # --------------------------------------------------------
    # Connect to Chroma
    # --------------------------------------------------------

    client = (
        chromadb.PersistentClient(
            path=CHROMA_PATH
        )
    )

    collection = (
        client.get_or_create_collection(
            name=COLLECTION_NAME
        )
    )

    count_before = collection.count()

    print()
    print(
        f"Collection: "
        f"{COLLECTION_NAME}"
    )

    print(
        f"Embedding model: "
        f"{EMBEDDING_MODEL}"
    )

    print(
        f"Documents before ingest: "
        f"{count_before}"
    )

    print()
    print(
        "Starting embedding..."
    )

    # --------------------------------------------------------
    # Embed and upsert
    # --------------------------------------------------------

    for index, chunk in enumerate(
        chunks,
        start=1,
    ):
        text = chunk["text"]

        response = ollama.embeddings(
            model=EMBEDDING_MODEL,
            prompt=text,
        )

        embedding = (
            response["embedding"]
        )

        print("DEBUG TEXT LENGTH:", len(text))
        print("DEBUG TEXT START:", text[:100])

        collection.upsert(
            ids=[
                chunk["chunk_id"]
            ],
            embeddings=[
                embedding
            ],
            documents=[
                text
            ],
            metadatas=[
                build_metadata(
                    chunk
                )
            ],
        )

        print(
            f"[{index}/{len(chunks)}] "
            f"{chunk['law_id']} "
            f"Article "
            f"{chunk['article_label']} "
            f"Chunk "
            f"{chunk['chunk_index']}"
        )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    count_after = collection.count()

    print()
    print("=" * 70)
    print("INGEST COMPLETED")
    print("=" * 70)

    print(
        f"Collection: "
        f"{COLLECTION_NAME}"
    )

    print(
        f"Documents before: "
        f"{count_before}"
    )

    print(
        f"Current chunks processed: "
        f"{len(chunks)}"
    )

    print(
        f"Documents after: "
        f"{count_after}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
