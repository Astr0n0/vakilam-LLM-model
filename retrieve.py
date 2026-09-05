import re

import chromadb
import ollama
from rank_bm25 import BM25Okapi

from config import (
    CHROMA_COLLECTION,
    CHROMA_PATH,
    EMBEDDING_MODEL,
    FINAL_TOP_K,
    KEYWORD_TOP_K,
    SEMANTIC_TOP_K,
)


# ============================================================
# Persian / English Digits
# ============================================================

PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
ENGLISH_DIGITS = "0123456789"


def normalize_digits(text):
    """
    Convert Persian and Arabic digits
    to English digits.
    """

    if text is None:
        return ""

    translation_table = str.maketrans(
        PERSIAN_DIGITS + ARABIC_DIGITS,
        ENGLISH_DIGITS + ENGLISH_DIGITS,
    )

    return str(text).translate(
        translation_table
    )


# ============================================================
# Persian Text Normalization
# ============================================================

def normalize_text(text):
    """
    Normalize Persian / Arabic text
    for matching and BM25.
    """

    if not text:
        return ""

    text = normalize_digits(text)

    # Arabic Yeh -> Persian Yeh
    text = text.replace(
        "ي",
        "ی",
    )

    # Arabic Kaf -> Persian Kaf
    text = text.replace(
        "ك",
        "ک",
    )

    # Remove Arabic diacritics
    text = re.sub(
        r"[\u064B-\u065F\u0670]",
        "",
        text,
    )

    # Normalize half-space
    text = text.replace(
        "\u200c",
        " ",
    )

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def tokenize_persian(text):
    """
    Simple tokenization for Persian
    legal text.
    """

    text = normalize_text(text)

    return re.findall(
        r"[\w\u0600-\u06FF]+",
        text,
    )


# ============================================================
# Supported Laws
# ============================================================

LAW_ALIASES = {
    "civil_law": (
        "قانون مدنی",
    ),

    "family_law": (
    "قانون حمایت از خانواده",
    "قانون حمایت خانواده",
    "حمایت از خانواده",
    "حمایت خانواده",
    "قانون خانواده",
    ),

    "islamic_criminal": (
        "قانون مجازات اسلامی",
        "مجازات اسلامی",
        "قانون مجازات",
    ),

    "civil_procedure_law": (
        "قانون آیین دادرسی مدنی",
        "آیین دادرسی مدنی",
        "آیین دادرسی دادگاه های عمومی و انقلاب در امور مدنی",
        "آیین دادرسی دادگاه‌های عمومی و انقلاب در امور مدنی",
        "دادرسی مدنی",
    ),

    "criminal_procedure_law": (
        "قانون آیین دادرسی کیفری",
        "آیین دادرسی کیفری",
        "دادرسی کیفری",
    ),
}


def detect_law_ids(query):
    """
    Detect explicitly mentioned laws.

    Returns:
        list[str]

    Empty list means that the query did
    not explicitly restrict the search
    to a particular law.
    """

    normalized_query = normalize_text(
        query
    )

    detected = []

    for law_id, aliases in (
        LAW_ALIASES.items()
    ):
        for alias in aliases:
            normalized_alias = (
                normalize_text(alias)
            )

            if (
                normalized_alias
                in normalized_query
            ):
                detected.append(
                    law_id
                )
                break

    return detected


# ============================================================
# Article Reference Detection
# ============================================================

def extract_article_reference(query):
    """
    Detect article references such as:

        ماده ۱۰
        ماده‌ی ۱۰
        ماده 218
        ماده ۲۱۸ مکرر
        Article 218

    Returns:
        {
            "article": "218",
            "article_suffix": "مکرر" | None,
            "article_key": "218_mokarrar" | "218"
        }

    or None.
    """

    normalized_query = normalize_text(
        query
    )

    pattern = (
        r"(?:ماده|ماده ی|مادهٔ|article)"
        r"\s*[-‌]?\s*"
        r"(?P<article>\d+)"
        r"(?:\s+(?P<suffix>مکرر))?"
    )

    match = re.search(
        pattern,
        normalized_query,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    article = match.group(
        "article"
    )

    suffix = match.group(
        "suffix"
    )

    if suffix == "مکرر":
        article_key = (
            f"{article}_mokarrar"
        )
    else:
        article_key = article
        suffix = None

    return {
        "article": article,
        "article_suffix": suffix,
        "article_key": article_key,
    }


# ============================================================
# ChromaDB
# ============================================================

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_collection(
    name=CHROMA_COLLECTION
)


# ============================================================
# Result Helpers
# ============================================================

def is_current_result(result):
    metadata = result.get(
        "metadata"
    ) or {}

    return (
        metadata.get("status")
        == "current"
    )


def result_identity(result):
    """
    Return the globally unique legal
    article identity.

    Example:

        ("civil_law", "10")
        ("family_law", "10")
        ("civil_law", "218_mokarrar")

    Article number alone is NOT a safe
    identity in a multi-law corpus.
    """

    metadata = result.get(
        "metadata"
    ) or {}

    law_id = metadata.get(
        "law_id"
    )

    article_key = metadata.get(
        "article_key"
    )

    if (
        law_id is None
        or article_key is None
    ):
        return None

    return (
        law_id,
        article_key,
    )


# ============================================================
# Exact Article Search
# ============================================================

def exact_article_search(
    article_reference,
    law_ids=None,
):
    """
    Exact lookup by canonical article_key.

    If law_ids is empty, return matching
    articles from every law.

    Example:

        ماده 10

    may return:

        civil_law / 10
        family_law / 10
        islamic_criminal / 10
        ...
    """

    if law_ids is None:
        law_ids = []

    article_key = (
        article_reference[
            "article_key"
        ]
    )

    exact = collection.get(
        where={
            "article_key": article_key
        },
        include=[
            "documents",
            "metadatas",
        ],
    )

    results = []

    for index in range(
        len(exact["ids"])
    ):
        metadata = (
            exact["metadatas"][index]
            or {}
        )

        # Current corpus safety guard.
        if (
            metadata.get("status")
            != "current"
        ):
            continue

        if (
            law_ids
            and metadata.get("law_id")
            not in law_ids
        ):
            continue

        results.append(
            {
                "id": (
                    exact["ids"][index]
                ),

                "document": (
                    exact[
                        "documents"
                    ][index]
                ),

                "metadata": metadata,

                "distance": 0.0,

                "retrieval_type": (
                    "exact"
                ),
            }
        )

    results.sort(
        key=lambda result: (
            result["metadata"].get(
                "law_id",
                "",
            ),
            int(
                result["metadata"].get(
                    "chunk_index",
                    0,
                )
            ),
        )
    )

    return results


def build_chroma_where(law_ids=None):
    """
    Build a Chroma metadata filter.

    Always restrict retrieval to current law.

    If the user explicitly mentions one or
    more laws, restrict retrieval to them.
    """

    if not law_ids:
        return {
            "status": "current"
        }

    if len(law_ids) == 1:
        return {
            "$and": [
                {
                    "status": "current"
                },
                {
                    "law_id": law_ids[0]
                },
            ]
        }

    return {
        "$and": [
            {
                "status": "current"
            },
            {
                "law_id": {
                    "$in": law_ids
                }
            },
        ]
    }


# ============================================================
# Semantic Search
# ============================================================

def semantic_search(
    query,
    top_k=SEMANTIC_TOP_K,
    law_ids=None,
):
    """
    Semantic search across all current
    laws using Qwen embeddings.
    """

    response = ollama.embeddings(
        model=EMBEDDING_MODEL,
        prompt=query,)

    query_embedding = (
        response["embedding"]
    )

    semantic = collection.query(
        query_embeddings=[
            query_embedding
        ],
        n_results=top_k,
        where=build_chroma_where(
            law_ids
        ),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    results = []

    if not semantic["ids"]:
        return results

    for index in range(
        len(semantic["ids"][0])
    ):
        metadata = (
            semantic[
                "metadatas"
            ][0][index]
            or {}
        )

        result = {
            "id": (
                semantic[
                    "ids"
                ][0][index]
            ),

            "document": (
                semantic[
                    "documents"
                ][0][index]
            ),

            "metadata": metadata,

            "distance": (
                semantic[
                    "distances"
                ][0][index]
            ),

            "retrieval_type": (
                "semantic"
            ),
        }

        # Defensive check.
        if is_current_result(
            result
        ):
            results.append(
                result
            )

    return results

# ============================================================
# Keyword / BM25 Search
# ============================================================

def keyword_search(
    query,
    top_k=KEYWORD_TOP_K,
    law_ids=None,
):
    """
    BM25 keyword search over all current
    legal chunks.
    """

    all_data = collection.get(
        where=build_chroma_where(
            law_ids
        ),
        include=[
            "documents",
            "metadatas",
        ],
    )

    documents = (
        all_data["documents"]
    )

    metadatas = (
        all_data["metadatas"]
    )

    ids = all_data["ids"]

    if not documents:
        return []

    tokenized_corpus = [
        tokenize_persian(
            document
        )
        for document in documents
    ]

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    query_tokens = (
        tokenize_persian(
            query
        )
    )

    if not query_tokens:
        return []

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = sorted(
        range(
            len(scores)
        ),
        key=lambda index:
            scores[index],
        reverse=True,
    )

    print("=== BM25 DEBUG ===")

    for index in ranked_indices[:10]:
        print(
            metadatas[index].get("article"),
            scores[index],
            documents[index][:80]
        )

    results = []

    for index in (
        ranked_indices[:top_k]
    ):
        metadata = (
            metadatas[index]
            or {}
        )

        result = {
            "id": ids[index],

            "document": (
                documents[index]
            ),

            "metadata": metadata,

            "keyword_score": float(
                scores[index]
            ),

            "distance": None,

            "retrieval_type": (
                "keyword"
            ),
        }

        if is_current_result(
            result
        ):
            results.append(
                result
            )

    return results


# ============================================================
# Reciprocal Rank Fusion
# ============================================================

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    exact_results=None,
    k=60,
):
    """
    Combine semantic and keyword rankings
    using Reciprocal Rank Fusion (RRF).

    Exact article matches always receive
    highest priority.
    """

    if exact_results is None:
        exact_results = []

    fused = {}

    # --------------------------------------------------------
    # Exact Results
    # --------------------------------------------------------

    for result in exact_results:
        result_id = result["id"]

        if result_id not in fused:
            fused[result_id] = {
                "result": result,
                "rrf_score": 0.0,
                "semantic_rank": None,
                "keyword_rank": None,
                "exact": True,
            }

    # --------------------------------------------------------
    # Semantic Ranking
    # --------------------------------------------------------

    for rank, result in enumerate(
        semantic_results,
        start=1,
    ):
        result_id = result["id"]

        if result_id not in fused:
            fused[result_id] = {
                "result": result,
                "rrf_score": 0.0,
                "semantic_rank": None,
                "keyword_rank": None,
                "exact": False,
            }

        fused[
            result_id
        ]["rrf_score"] += (
            1.0 / (k + rank)
        )

        fused[
            result_id
        ]["semantic_rank"] = rank

    # --------------------------------------------------------
    # Keyword Ranking
    # --------------------------------------------------------

    for rank, result in enumerate(
        keyword_results,
        start=1,
    ):
        result_id = result["id"]

        if result_id not in fused:
            fused[result_id] = {
                "result": result,
                "rrf_score": 0.0,
                "semantic_rank": None,
                "keyword_rank": None,
                "exact": False,
            }

        fused[
            result_id
        ]["rrf_score"] += (
            1.0 / (k + rank)
        )

        fused[
            result_id
        ]["keyword_rank"] = rank

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            item["exact"],
            item["rrf_score"],
        ),
        reverse=True,
    )

    print("=== RRF DEBUG ===")

    for item in ranked[:5]:
        r = item["result"]
        print(
            r["id"],
            len(r.get("document", "")),
            r.get("metadata", {}).get("article")
        )

    final_results = []

    for item in ranked:
        result = (
            item["result"].copy()
        )

        result["rrf_score"] = (
            item["rrf_score"]
        )

        result["semantic_rank"] = (
            item["semantic_rank"]
        )

        result["keyword_rank"] = (
            item["keyword_rank"]
        )

        final_results.append(
            result
        )

    return final_results[
        :FINAL_TOP_K
    ]


# ============================================================
# Main Retrieval
# ============================================================

def retrieve(query):
    """
    Main multi-law retrieval pipeline.

    Explicit article reference:
        Exact lookup using article_key
        and optional detected law.

    Normal legal question:
        Semantic search
        +
        BM25
        +
        RRF
    """

    if not query:
        return []

    query = query.strip()

    if not query:
        return []

    article_reference = (
        extract_article_reference(
            query
        )
    )

    detected_law_ids = (
        detect_law_ids(
            query
        )
    )

    exact_results = []
    semantic_results = []
    keyword_results = []

    # --------------------------------------------------------
    # Exact Article Lookup
    # --------------------------------------------------------

    if article_reference is not None:
        exact_results = (
            exact_article_search(
                article_reference,
                law_ids=(
                    detected_law_ids
                ),
            )
        )

    # --------------------------------------------------------
    # Normal Hybrid Search
    # --------------------------------------------------------

    else:
        semantic_results = (
            semantic_search(
                query,
                top_k=SEMANTIC_TOP_K,
                law_ids=detected_law_ids,
            )
        )

        print("=== SEMANTIC DEBUG ===")
        for x in semantic_results[:3]:
            print(
                x["id"],
                len(x.get("document", "")),
                x.get("document", "")[:100]
            )

        keyword_results = (
            keyword_search(
                query,
                top_k=KEYWORD_TOP_K,
                law_ids=detected_law_ids,
            )
        )

    print("=== EXACT DEBUG ===")
    for x in exact_results:
        print(
            x["id"],
            x.get("metadata", {}).get("article"),
            x.get("document", "")[:100]
        )

    print("=== KEYWORD DEBUG ===")

    for x in keyword_results[:10]:
        print(
            x["id"],
            x.get("metadata", {}).get("article"),
            len(x.get("document", "")),
            x.get("document", "")[:100]
        )

    return reciprocal_rank_fusion(
        semantic_results=(
            semantic_results
        ),
        keyword_results=(
            keyword_results
        ),
        exact_results=(
            exact_results
        ),
    )


# ============================================================
# Diagnostics
# ============================================================

def print_results(
    query,
    results,
):
    print()
    print("=" * 70)
    print("QUERY")
    print("=" * 70)
    print(query)

    print()
    print("=" * 70)
    print(
        "FINAL RETRIEVED RESULTS"
    )
    print("=" * 70)

    if not results:
        print(
            "No relevant results found."
        )
        return

    for index, result in enumerate(
        results,
        start=1,
    ):
        metadata = (
            result["metadata"]
        )

        identity = (
            result_identity(
                result
            )
        )

        print()
        print(
            f"Result #{index}"
        )
        print("-" * 70)

        print(
            "Law: "
            f"{metadata.get('law_name')}"
        )

        print(
            "Law ID: "
            f"{metadata.get('law_id')}"
        )

        print(
            "Article: "
            f"{metadata.get('article_label')}"
        )

        print(
            "Article key: "
            f"{metadata.get('article_key')}"
        )

        print(
            "Identity: "
            f"{identity}"
        )

        print(
            "Status: "
            f"{metadata.get('status')}"
        )

        print(
            "Version: "
            f"{metadata.get('version')}"
        )

        print(
            "Version type: "
            f"{metadata.get('version_type')}"
        )

        print(
            "Version date: "
            f"{metadata.get('version_date')}"
        )

        print(
            "Chunk: "
            f"{metadata.get('chunk_index')}"
            "/"
            f"{metadata.get('chunk_count')}"
        )

        print(
            "Retrieval type: "
            f"{result.get('retrieval_type')}"
        )

        print(
            "Semantic rank: "
            f"{result.get('semantic_rank')}"
        )

        print(
            "Keyword rank: "
            f"{result.get('keyword_rank')}"
        )

        print(
            "RRF score: "
            f"{result.get('rrf_score', 0):.6f}"
        )

        print(
            "Distance: "
            f"{result.get('distance')}"
        )

        print()
        print("Text:")

        print(
            result.get(
                "document",
                "",
            )
        )


# ============================================================
# Command-line Test
# ============================================================

if __name__ == "__main__":

    query = input(
        "Enter your legal question: "
    ).strip()

    if not query:
        print(
            "Question cannot be empty."
        )
        raise SystemExit

    results = retrieve(
        query
    )

    print_results(
        query,
        results,
    )