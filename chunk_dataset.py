from pathlib import Path
import argparse
import json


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

DEFAULT_MAX_CHARS = 1000


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create retrieval chunks from a "
            "canonical legal dataset."
        )
    )

    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Dataset config name without .json, "
            "for example: family-law"
        ),
    )

    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="Maximum characters per chunk",
    )

    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Optional explicit output path. "
            "If omitted, it is derived from "
            "the canonical dataset path."
        ),
    )

    return parser.parse_args()


# ============================================================
# Config
# ============================================================

def load_config(config_name):
    config_path = (
        CONFIG_DIR / f"{config_name}.json"
    )

    if not config_path.exists():
        raise FileNotFoundError(
            f"Dataset config does not exist: "
            f"{config_path}"
        )

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def derive_output_path(
    canonical_path,
):
    """
    Example:

    canonical:
    law-rag/data/canonical/family/
    family-law-canonical.json

    output:
    law-rag/data/chunks/family/
    family-law-chunks.json
    """

    try:
        relative_path = (
            canonical_path.relative_to(
                CANONICAL_ROOT
            )
        )

    except ValueError as exc:
        raise ValueError(
            "Canonical dataset must be under "
            f"{CANONICAL_ROOT}"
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
# Chunk splitting
# ============================================================

def find_split_position(
    text,
    max_chars,
):
    """
    Prefer natural boundaries near the end
    of the chunk.
    """

    minimum_position = int(
        max_chars * 0.5
    )

    # Paragraph / line boundaries
    for boundary in (
        "\n\n",
        "\n",
    ):
        position = text.rfind(
            boundary,
            0,
            max_chars,
        )

        if position >= minimum_position:
            return position + len(boundary)

    # Sentence punctuation.
    #
    # Unicode escapes are used for Persian
    # punctuation to avoid terminal encoding
    # problems.
    punctuation = (
        ".",       # full stop
        "!",       # exclamation
        "\u061F",  # Persian question mark
        "\u061B",  # Persian semicolon
        "\u060C",  # Persian comma
    )

    positions = []

    for character in punctuation:
        position = text.rfind(
            character,
            0,
            max_chars,
        )

        if position >= minimum_position:
            positions.append(
                position + len(character)
            )

    if positions:
        return max(positions)

    return max_chars


def split_long_text(
    text,
    max_chars,
):
    """
    Split a long article using natural
    boundaries when possible.
    """

    text = text.strip()

    if not text:
        return []

    chunks = []

    remaining = text

    while len(remaining) > max_chars:

        split_position = (
            find_split_position(
                remaining,
                max_chars,
            )
        )

        chunk = remaining[
            :split_position
        ].strip()

        if not chunk:
            split_position = max_chars

            chunk = remaining[
                :split_position
            ].strip()

        chunks.append(chunk)

        remaining = remaining[
            split_position:
        ].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


# ============================================================
# Chunk builder
# ============================================================

def build_chunks(
    documents,
    max_chars,
):
    chunks = []

    for document in documents:

        document_id = document["id"]

        text = document["text"]

        chunk_texts = split_long_text(
            text,
            max_chars,
        )

        chunk_count = len(chunk_texts)

        if chunk_count == 0:
            raise ValueError(
                "Canonical document has no "
                f"text: {document_id}"
            )

        for (
            chunk_index,
            chunk_text,
        ) in enumerate(chunk_texts):

            # document["id"] already contains:
            #
            # law_id
            # article identity
            # status
            # version index
            #
            # Therefore this stays unique
            # across all laws and versions.

            chunk_id = (
                f"{document_id}_"
                f"chunk_{chunk_index}"
            )

            chunks.append(
                {
                    "chunk_id": chunk_id,

                    "document_id": (
                        document_id
                    ),

                    "law_id": (
                        document["law_id"]
                    ),

                    "law_name": (
                        document["law_name"]
                    ),

                    "category": (
                        document["category"]
                    ),

                    "article": (
                        document["article"]
                    ),

                    "article_suffix": (
                        document.get(
                            "article_suffix"
                        )
                    ),

                    "article_label": (
                        document[
                            "article_label"
                        ]
                    ),

                    "article_key": (
                        document[
                            "article_key"
                        ]
                    ),

                    "version": (
                        document.get(
                            "version"
                        )
                    ),

                    "version_type": (
                        document.get(
                            "version_type"
                        )
                    ),

                    "version_date": (
                        document.get(
                            "version_date"
                        )
                    ),

                    "status": (
                        document["status"]
                    ),

                    "source": (
                        document["source"]
                    ),

                    "chunk_index": (
                        chunk_index
                    ),

                    "chunk_count": (
                        chunk_count
                    ),

                    "text": (
                        chunk_text
                    ),
                }
            )

    return chunks


# ============================================================
# Validation
# ============================================================

def validate_chunks(
    documents,
    chunks,
    max_chars,
):
    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    unique_chunk_ids = set(
        chunk_ids
    )

    source_document_ids = {
        document["id"]
        for document in documents
    }

    chunk_document_ids = {
        chunk["document_id"]
        for chunk in chunks
    }

    missing_documents = (
        source_document_ids
        - chunk_document_ids
    )

    empty_chunks = [
        chunk["chunk_id"]
        for chunk in chunks
        if not chunk["text"].strip()
    ]

    oversized_chunks = [
        chunk["chunk_id"]
        for chunk in chunks
        if len(chunk["text"]) > max_chars
    ]

    duplicate_chunk_count = (
        len(chunk_ids)
        - len(unique_chunk_ids)
    )

    max_observed_chars = max(
        (
            len(chunk["text"])
            for chunk in chunks
        ),
        default=0,
    )

    print()
    print("=" * 70)
    print("CHUNK VALIDATION")
    print("=" * 70)

    print(
        f"Canonical documents: "
        f"{len(documents)}"
    )

    print(
        f"Generated chunks: "
        f"{len(chunks)}"
    )

    print(
        f"Unique chunk IDs: "
        f"{len(unique_chunk_ids)}"
    )

    print(
        f"Max configured chars: "
        f"{max_chars}"
    )

    print(
        f"Max observed chars: "
        f"{max_observed_chars}"
    )

    print()

    if duplicate_chunk_count:
        print(
            "ERROR: Duplicate chunk IDs: "
            f"{duplicate_chunk_count}"
        )
    else:
        print(
            "No duplicate chunk IDs."
        )

    if missing_documents:
        print(
            "ERROR: Documents without chunks:"
        )

        for document_id in sorted(
            missing_documents
        ):
            print(
                f"  {document_id}"
            )
    else:
        print(
            "All canonical documents "
            "have chunks."
        )

    if empty_chunks:
        print(
            "ERROR: Empty chunks: "
            f"{len(empty_chunks)}"
        )
    else:
        print(
            "No empty chunks."
        )

    if oversized_chunks:
        print(
            "ERROR: Oversized chunks: "
            f"{len(oversized_chunks)}"
        )
    else:
        print(
            "No oversized chunks."
        )

    print("=" * 70)

    if (
        duplicate_chunk_count
        or missing_documents
        or empty_chunks
        or oversized_chunks
    ):
        raise ValueError(
            "Chunk validation failed."
        )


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

    if not canonical_path.exists():
        raise FileNotFoundError(
            "Canonical dataset does not "
            f"exist: {canonical_path}"
        )

    if args.output:
        output_path = Path(
            args.output
        )
    else:
        output_path = (
            derive_output_path(
                canonical_path
            )
        )

    print(
        f"Loading canonical dataset: "
        f"{canonical_path}"
    )

    with canonical_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        documents = json.load(file)

    chunks = build_chunks(
        documents,
        args.max_chars,
    )

    validate_chunks(
        documents,
        chunks,
        args.max_chars,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print(
        "Chunked dataset written to:"
    )

    print(
        output_path
    )


if __name__ == "__main__":
    main()
