import re

from retrieve import (
    LAW_ALIASES,
    normalize_digits,
)


# =========================
# Normalization
# =========================

def normalize_citation_text(text):
    """
    Normalize text for citation matching.
    """

    if not text:
        return ""

    text = normalize_digits(
        str(text)
    )

    text = (
        text
        .replace("ي", "ی")
        .replace("ك", "ک")
        .replace("\u200c", " ")
    )

    # Remove Markdown formatting that may
    # wrap article numbers or law names.
    text = re.sub(
        r"[*_`]+",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def normalize_article_key(
    article,
    suffix=None
):
    """
    Build the canonical article identity
    used by the multi-law corpus.
    """

    article = normalize_digits(
        str(article)
    ).strip()

    if suffix:
        normalized_suffix = (
            normalize_citation_text(
                suffix
            )
        )

        if normalized_suffix == "مکرر":
            return (
                f"{article}_mokarrar"
            )

    return article


# =========================
# Law Alias Index
# =========================

def build_law_alias_index():
    """
    Build normalized aliases for law detection.
    """

    alias_index = []

    for law_id, aliases in (
        LAW_ALIASES.items()
    ):
        for alias in aliases:
            normalized_alias = (
                normalize_citation_text(
                    alias
                )
            )

            if normalized_alias:
                alias_index.append(
                    (
                        law_id,
                        normalized_alias
                    )
                )

    # Prefer longer aliases first.
    alias_index.sort(
        key=lambda item: len(
            item[1]
        ),
        reverse=True
    )

    return alias_index


LAW_ALIAS_INDEX = (
    build_law_alias_index()
)


# =========================
# Citation Extraction
# =========================

ARTICLE_PATTERN = re.compile(
    r"(?:ماده|article)\s*"
    r"(\d+)"
    r"(?:\s+(مکرر))?",
    flags=re.IGNORECASE
)


def detect_nearest_law(
    text,
    article_start,
    article_end,
    window_size=120
):
    """
    Detect the law name closest to an
    article citation.

    A citation without an identifiable law
    is intentionally treated as ambiguous
    in the multi-law corpus.
    """

    window_start = max(
        0,
        article_start - window_size
    )

    window_end = min(
        len(text),
        article_end + window_size
    )

    window = text[
        window_start:window_end
    ]

    article_local_start = (
        article_start - window_start
    )

    article_local_end = (
        article_end - window_start
    )

    candidates = []

    for law_id, alias in (
        LAW_ALIAS_INDEX
    ):
        search_from = 0

        while True:
            index = window.find(
                alias,
                search_from
            )

            if index == -1:
                break

            alias_start = index
            alias_end = (
                index + len(alias)
            )

            if alias_end <= (
                article_local_start
            ):
                distance = (
                    article_local_start
                    - alias_end
                )

            elif alias_start >= (
                article_local_end
            ):
                distance = (
                    alias_start
                    - article_local_end
                )

            else:
                distance = 0

            candidates.append(
                (
                    distance,
                    -len(alias),
                    law_id,
                    alias
                )
            )

            search_from = (
                index + 1
            )

    if not candidates:
        return None

    candidates.sort()

    return candidates[0][2]


def extract_citations(answer):
    """
    Extract law-aware article citations.

    Each citation identity is:

        (law_id, article_key)

    Examples:

        ماده 10 قانون مدنی
            -> ('civil_law', '10')

        ماده 218 مکرر قانون مدنی
            -> ('civil_law',
                '218_mokarrar')

    If no law can be associated with the
    article citation, law_id is None.
    """

    if not answer:
        return set()

    normalized_answer = (
        normalize_citation_text(
            answer
        )
    )

    citations = set()

    for match in (
        ARTICLE_PATTERN.finditer(
            normalized_answer
        )
    ):
        article = match.group(1)
        suffix = match.group(2)

        article_key = (
            normalize_article_key(
                article,
                suffix
            )
        )

        law_id = detect_nearest_law(
            normalized_answer,
            match.start(),
            match.end()
        )

        citations.add(
            (
                law_id,
                article_key
            )
        )

    return citations


# =========================
# Source Identity Extraction
# =========================

def extract_source_identities(
    sources
):
    """
    Extract canonical law/article identities
    from retrieved sources.
    """

    identities = set()

    for source in sources:
        metadata = source.get(
            "metadata",
            {}
        )

        law_id = metadata.get(
            "law_id"
        )

        article_key = metadata.get(
            "article_key"
        )

        if not law_id:
            continue

        if not article_key:
            article = metadata.get(
                "article"
            )

            suffix = metadata.get(
                "article_suffix"
            )

            if article is None:
                continue

            article_key = (
                normalize_article_key(
                    article,
                    suffix
                )
            )

        article_key = normalize_digits(
            str(article_key)
        ).strip()

        identities.add(
            (
                str(law_id),
                article_key
            )
        )

    return identities


# =========================
# Validation
# =========================

def validate_citations(
    answer,
    sources
):
    """
    Validate citations using the complete
    multi-law identity:

        law_id + article_key

    Rules:

    1. At least one legal citation must
       exist in an answerable generated
       response.

    2. Every cited article must identify
       its law.

    3. Every cited identity must exist in
       the retrieved sources.

    4. ماده N and ماده N مکرر are treated
       as different identities.
    """

    cited_identities = (
        extract_citations(
            answer
        )
    )

    source_identities = (
        extract_source_identities(
            sources
        )
    )

    ambiguous_citations = {
        identity
        for identity
        in cited_identities
        if identity[0] is None
    }

    resolved_citations = {
        identity
        for identity
        in cited_identities
        if identity[0] is not None
    }

    invalid_citations = (
        resolved_citations
        - source_identities
    )

    missing_citations = (
        not cited_identities
    )

    valid = (
        not missing_citations
        and not ambiguous_citations
        and not invalid_citations
    )

    return {
        "valid": valid,

        "cited_identities":
            cited_identities,

        "source_identities":
            source_identities,

        "ambiguous_citations":
            ambiguous_citations,

        "invalid_citations":
            invalid_citations,

        "missing_citations":
            missing_citations,
    }