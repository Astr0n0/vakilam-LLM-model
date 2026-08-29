from pathlib import Path
import argparse
import json
import re


# ============================================================
# Article header parser
# ============================================================

ARTICLE_HEADER_PATTERN = re.compile(
    r"^[\ufeff\u200c\u200f \t]*"
    r"(?P<historical_bracket>\[)?"
    r"ماده[ \t]*"
    r"(?P<number>[۰-۹٠-٩0-9]+)"
    r"(?:[ \t]+(?P<suffix>مکرر))?"
    r"[ \t]*"
    r"(?:"
    r"(?P<pre_version>"
    r"\[[^\]\r\n]+\]"
    r"|"
    r"\([^\)\r\n]+\)"
    r")"
    r"[ \t]*"
    r")?"
    r"(?P<separator>[-–—ـ:]|$)"
    r"[ \t]*"
    r"(?P<rest>.*)$"
)


INLINE_VERSION_PATTERN = re.compile(
    r"^\[?[ \t]*"
    r"(?P<version>"
    r"(?:"
    r"اصلاحی|اصلاحي|"
    r"الحاقی|الحاقي|"
    r"حذفی|حذفي|"
    r"حذف|"
    r"منسوخه|"
    r"مصوب"
    r")"
    r"(?:[ \t]+مجدد)?"
    r"(?:"
    r"[ \t]+"
    r"[۰-۹٠-٩0-9]{1,4}"
    r"(?:[/ˏ][۰-۹٠-٩0-9]{1,2})"
    r"(?:[/ˏ][۰-۹٠-٩0-9]{1,4})"
    r")?"
    r")"
    r"[ \t]*\]?"
    r"(?P<tail>.*)$"
)


VERSION_ONLY_LINE_PATTERN = re.compile(
    r"^\s*"
    r"(?:"
    r"\[(?P<bracket>[^\]\r\n]+)\]"
    r"|"
    r"\((?P<paren>[^\)\r\n]+)\)"
    r")"
    r"\s*(?:[-–—ـ]\s*)?$"
)


VERSION_PREFIX_PATTERN = re.compile(
    r"^(?:"
    r"اصلاحی|اصلاحي|"
    r"الحاقی|الحاقي|"
    r"حذفی|حذفي|"
    r"حذف|"
    r"منسوخه|"
    r"مصوب"
    r")\b"
)

STRUCTURAL_HEADING_PATTERN = re.compile(
    r"^\s*"
    r"(?:"
        r"جلد|"
        r"کتاب|"
        r"باب|"
        r"فصل|"
        r"مبحث|"
        r"گفتار|"
        r"قسمت|"
        r"بخش"
    r")"
    r"\s+.+$"
)


def strip_version_wrappers(value):
    if not value:
        return None

    value = value.strip()

    if (
        len(value) >= 2
        and (
            (
                value.startswith("[")
                and value.endswith("]")
            )
            or (
                value.startswith("(")
                and value.endswith(")")
            )
        )
    ):
        value = value[1:-1].strip()

    return value or None


def extract_version_from_following_lines(
    lines,
    header_index,
):
    versions = []

    index = header_index + 1

    while index < len(lines):
        line = lines[index]

        if not line.strip():
            break

        match = VERSION_ONLY_LINE_PATTERN.match(
            line
        )

        if not match:
            break

        value = (
            match.group("bracket")
            or match.group("paren")
            or ""
        ).strip()

        if not VERSION_PREFIX_PATTERN.match(
            value
        ):
            break

        versions.append(value)
        index += 1

    return versions


def extract_inline_version(rest):
    if not rest:
        return None

    match = INLINE_VERSION_PATTERN.match(
        rest
    )

    if not match:
        return None

    return match.group("version").strip()


def unwrap_historical_text(text):
    """
    Historical versions in the civil-law source
    are commonly wrapped in one outer [...] block.

    Example:

    [ماده ۲۱۸- [مصوب ۱۳۰۷/۲/۱۸]
    ...
    نافذ نیست.]

    Remove only the outer wrapper.
    """

    text = text.strip()

    if text.startswith("["):
        text = text[1:].lstrip()

    if text.endswith("]"):
        text = text[:-1].rstrip()

    return text


def extract_articles(text: str):
    lines = text.splitlines(
        keepends=True
    )

    headers = []

    offset = 0

    for line_index, line in enumerate(lines):

        clean_line = line.rstrip(
            "\r\n"
        )

        match = ARTICLE_HEADER_PATTERN.match(
            clean_line
        )

        if match:
            version_candidates = []

            pre_version = (
                strip_version_wrappers(
                    match.group(
                        "pre_version"
                    )
                )
            )

            if (
                pre_version
                and VERSION_PREFIX_PATTERN.match(
                    pre_version
                )
            ):
                version_candidates.append(
                    pre_version
                )

            inline_version = (
                extract_inline_version(
                    match.group("rest") or ""
                )
            )

            if inline_version:
                version_candidates.append(
                    inline_version
                )

            version_candidates.extend(
                extract_version_from_following_lines(
                    lines,
                    line_index,
                )
            )

            article = match.group(
                "number"
            )

            article_suffix = match.group(
                "suffix"
            )

            article_label = article

            if article_suffix:
                article_label = (
                    f"{article} "
                    f"{article_suffix}"
                )

            headers.append(
                {
                    "start": offset,

                    "article": article,

                    "article_suffix": (
                        article_suffix
                    ),

                    "article_label": (
                        article_label
                    ),

                    "version": (
                        version_candidates[-1]
                        if version_candidates
                        else None
                    ),

                    # True means that the source
                    # explicitly wrapped this record
                    # as an older/historical variant.
                    "historical_hint": bool(
                        match.group(
                            "historical_bracket"
                        )
                    ),
                }
            )

        offset += len(line)

    documents = []

    for index, header in enumerate(
        headers
    ):
        if index + 1 < len(headers):
            end = headers[
                index + 1
            ]["start"]
        else:
            end = len(text)

        article_text = text[
        header["start"]:end
        ].strip()

        if header["historical_hint"]:
            article_text = (
                unwrap_historical_text(
                    article_text
                )
            )

        article_text = (
            strip_trailing_structural_headings(
                article_text
            )
        )

        documents.append(
            {
                "article": (
                    header["article"]
                ),

                "article_suffix": (
                    header[
                        "article_suffix"
                    ]
                ),

                "article_label": (
                    header[
                        "article_label"
                    ]
                ),

                "version": (
                    header["version"]
                ),

                "historical_hint": (
                    header[
                        "historical_hint"
                    ]
                ),

                "text": article_text,
            }
        )

    return documents


def strip_trailing_structural_headings(text):
    """
    Remove structural headings that appear
    between the end of an article and the
    beginning of the next article.

    Example:

    ... متن ماده

    فصل سوم: در اثر معاملات

    مبحث اول: در قواعد عمومی
    """

    lines = text.rstrip().splitlines()

    while lines:

        # Remove trailing blank lines.
        while lines and not lines[-1].strip():
            lines.pop()

        if not lines:
            break

        # Remove only headings at the very
        # end of the article block.
        if STRUCTURAL_HEADING_PATTERN.match(
            lines[-1]
        ):
            lines.pop()
            continue

        break

    return "\n".join(lines).rstrip()


# ============================================================
# Digit normalization
# ============================================================

PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
ENGLISH_DIGITS = "0123456789"

DIGIT_TRANSLATION = str.maketrans(
    PERSIAN_DIGITS + ARABIC_DIGITS,
    ENGLISH_DIGITS + ENGLISH_DIGITS,
)


def normalize_digits(value):
    return str(value).translate(
        DIGIT_TRANSLATION
    )


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract legal articles from "
            "a raw Persian law text."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to raw TXT law file",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path to output JSON file",
    )

    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    input_path = Path(
        args.input
    )

    output_path = Path(
        args.output
    )

    if not input_path.exists():
        raise FileNotFoundError(
            "Input file does not exist: "
            f"{input_path}"
        )

    text = input_path.read_text(
        encoding="utf-8"
    )

    documents = extract_articles(
        text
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
            documents,
            file,
            ensure_ascii=False,
            indent=2,
        )

    unique_article_identities = {
        (
            normalize_digits(
                document["article"]
            ),
            (
                document.get(
                    "article_suffix"
                )
                or ""
            ).strip(),
        )
        for document in documents
    }

    print("=" * 70)
    print("LEGAL CORPUS PREPROCESS")
    print("=" * 70)
    print(
        f"Input: {input_path}"
    )
    print(
        f"Output: {output_path}"
    )
    print(
        "Extracted records: "
        f"{len(documents)}"
    )
    print(
        "Unique article identities: "
        f"{len(unique_article_identities)}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
