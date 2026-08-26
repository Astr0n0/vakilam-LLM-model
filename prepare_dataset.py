import json
import re
from collections import defaultdict
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

import argparse


def get_config_path():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
        help="Dataset config name"
    )

    args = parser.parse_args()

    return Path(
        f"law-rag/schema/dataset-configs/{args.config}.json"
    )


CONFIG_PATH = get_config_path()


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


CONFIG = load_config()

LAW_ID = CONFIG["law_id"]
LAW_NAME = CONFIG["law_name"]
CATEGORY = CONFIG["category"]

INPUT_PATH = Path(CONFIG["source"]["raw"])
OUTPUT_PATH = Path(CONFIG["source"]["canonical"])


# ============================================================
# Persian / Arabic digits
# ============================================================

PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
ENGLISH_DIGITS = "0123456789"

DIGIT_TRANSLATION = str.maketrans(
    PERSIAN_DIGITS + ARABIC_DIGITS,
    ENGLISH_DIGITS + ENGLISH_DIGITS,
)


# ============================================================
# Text normalization
# ============================================================

def normalize_digits(text: str) -> str:
    return text.translate(DIGIT_TRANSLATION)


def normalize_article(article: str) -> str:
    """
    Convert Persian/Arabic digits to English digits.
VERSION_
    Example:
        '۲۱۸' -> '218'
    """
    return normalize_digits(str(article)).strip()


def normalize_text(text: str) -> str:
    """
    Conservative normalization.

    We intentionally do NOT aggressively modify the legal text.
    The original text must remain untouched.
    """

    if not isinstance(text, str):
        return ""

    text = text.replace("\u200c", "\u200c")  # preserve ZWNJ
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Normalize Arabic characters commonly found in Persian text.
    text = text.replace("ي", "ی")
    text = text.replace("ى", "ی")
    text = text.replace("ك", "ک")

    # Normalize repeated spaces, but preserve line structure.
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# Version parsing
# ============================================================

VERSION_PATTERN = re.compile(
    r"^(?P<type>"
    r"اصلاحی|"
    r"الحاقی(?:\s+مجدد)?|"
    r"حذف|"
    r"حذفی|"
    r"منسوخه|"
    r"مصوب"
    r")"
    r"(?:\s+)?"
    r"(?P<date>"
    r"[۰-۹٠-٩0-9]{1,4}"
    r"(?:[/ˏ][۰-۹٠-٩0-9]{1,2})"
    r"(?:[/ˏ][۰-۹٠-٩0-9]{1,4})"
    r")?$"
)


def parse_version(version):
    """
    Convert the raw version string into structured metadata.

    Examples:

        اصلاحی ۱۳۷۰/۸/۱۴
        -> {
            "version_type": "amendment",
            "version_date": "1370/08/14"
        }

        حذفی ۱۳۶۱/۱۰/۸
        -> {
            "version_type": "repealed",
            "version_date": "1361/10/08"
        }

        مصوب ۱۳۰۷/۲/۱۸
        -> {
            "version_type": "original",
            "version_date": "1307/02/18"
        }

        None
        -> {
            "version_type": "unspecified",
            "version_date": None
        }
    """

    if version is None:
        return {
            "version_type": "unspecified",
            "version_date": None,
        }

    version = normalize_text(
        str(version)
    ).strip()

    match = VERSION_PATTERN.match(version)

    if not match:
        return {
            "version_type": "unknown",
            "version_date": None,
        }

    raw_type = match.group("type")
    raw_date = match.group("date")

    type_mapping = {
    "اصلاحی": "amendment",
    "الحاقی": "addition",
    "الحاقی مجدد": "addition",
    "حذف": "repealed",
    "حذفی": "repealed",
    "منسوخه": "repealed",
    "مصوب": "original",
    }

    version_type = type_mapping[raw_type]

    version_date = None

    if raw_date:
        normalized_date = normalize_digits(
            raw_date
        ).replace("ˏ", "/")

        parts = normalized_date.split("/")

        if len(parts) != 3:
            return {
                "version_type": "unknown",
                "version_date": None,
            }

        first, second, third = parts

        # YYYY/MM/DD
        #
        # Example:
        # 1370/8/14
        if len(first) == 4:
            year = first
            month = second
            day = third

        # DD/MM/YYYY
        #
        # Example:
        # 24ˏ03ˏ1394
        elif len(third) == 4:
            day = first
            month = second
            year = third

        else:
            return {
                "version_type": "unknown",
                "version_date": None,
            }

        month = month.zfill(2)
        day = day.zfill(2)

        version_date = (
            f"{year}/{month}/{day}"
        )

    return {
        "version_type": version_type,
        "version_date": version_date,
    }


# ============================================================
# Determine legal status
# ============================================================

def determine_status(records):
    """
    Determine the legal status of every version
    belonging to one article identity.

    Rules:

    1. A later repeal overrides an older
       amendment/addition.

    2. A later amendment/addition may reactivate
       an article after an older repeal.

    3. If no amendment/addition exists, a repeal
       means the article has no current version.

    4. Historical source records must never be
       preferred over an equivalent non-historical
       record.

    5. Unknown version formats are never selected
       as current.
    """

    parsed = []

    for index, record in enumerate(records):
        metadata = parse_version(
            record.get("version")
        )

        parsed.append({
            "index": index,
            "record": record,
            "historical_hint": bool(
                record.get(
                    "historical_hint",
                    False,
                )
            ),
            **metadata,
        })

    # --------------------------------------------------------
    # Helper: sortable date
    # --------------------------------------------------------

    def date_key(item):
        date = item["version_date"]

        if not date:
            return (-1, -1, -1)

        year, month, day = map(
            int,
            date.split("/"),
        )

        return (
            year,
            month,
            day,
        )

    def candidate_key(item):
        """
        Prefer:
        1. newer date
        2. non-historical source
        3. later record as final tie-breaker
        """

        return (
            date_key(item),
            (
                1
                if not item[
                    "historical_hint"
                ]
                else 0
            ),
            item["index"],
        )

    # --------------------------------------------------------
    # Classify legal events
    # --------------------------------------------------------

    repealed = [
        item
        for item in parsed
        if item["version_type"]
        == "repealed"
    ]

    amendments = [
        item
        for item in parsed
        if item["version_type"]
        in {
            "amendment",
            "addition",
        }
    ]

    base_versions = [
        item
        for item in parsed
        if item["version_type"]
        in {
            "original",
            "unspecified",
        }
    ]

    # --------------------------------------------------------
    # Find candidate current version
    # --------------------------------------------------------

    current_candidate = None

    if amendments:
        current_candidate = max(
            amendments,
            key=candidate_key,
        )

    elif base_versions:
        dated_base_versions = [
            item
            for item in base_versions
            if item["version_date"]
            is not None
        ]

        if dated_base_versions:
            current_candidate = max(
                dated_base_versions,
                key=candidate_key,
            )

        else:
            non_historical = [
                item
                for item in base_versions
                if not item[
                    "historical_hint"
                ]
            ]

            candidates = (
                non_historical
                or base_versions
            )

            current_candidate = max(
                candidates,
                key=candidate_key,
            )

    # --------------------------------------------------------
    # Apply repeal chronology
    # --------------------------------------------------------

    current_index = None

    if current_candidate is not None:

        if not repealed:
            current_index = (
                current_candidate["index"]
            )

        elif (
            current_candidate[
                "version_type"
            ]
            in {
                "amendment",
                "addition",
            }
        ):
            latest_repeal = max(
                repealed,
                key=candidate_key,
            )

            candidate_date = (
                current_candidate[
                    "version_date"
                ]
            )

            repeal_date = (
                latest_repeal[
                    "version_date"
                ]
            )

            # A dated amendment/addition is current
            # only when it is strictly later than
            # the latest dated repeal.
            if (
                candidate_date
                and repeal_date
                and date_key(
                    current_candidate
                )
                > date_key(
                    latest_repeal
                )
            ):
                current_index = (
                    current_candidate[
                        "index"
                    ]
                )

            # If chronology is ambiguous,
            # remain conservative and expose
            # no current version.

        # A base/original version cannot remain
        # current when a repeal exists and no
        # later amendment/addition was found.

    # --------------------------------------------------------
    # Assign final status
    # --------------------------------------------------------

    result = []

    for item in parsed:
        status = "historical"

        if (
            item["version_type"]
            == "repealed"
        ):
            status = "repealed"

        if (
            item["index"]
            == current_index
        ):
            status = "current"

        result.append({
            "index": item["index"],
            "status": status,
            "version_type": (
                item["version_type"]
            ),
            "version_date": (
                item["version_date"]
            ),
        })

    return result


# ============================================================
# Build canonical dataset
# ============================================================

def build_dataset(data):

    grouped = defaultdict(list)

    # --------------------------------------------------------
    # Group by real article identity
    # --------------------------------------------------------

    for record in data:

        article = normalize_article(
            record["article"]
        )

        article_suffix = (
            record.get("article_suffix")
            or ""
        ).strip()

        article_identity = (
            f"{article} {article_suffix}"
        ).strip()

        grouped[article_identity].append(
            record
        )

    canonical = []

    # --------------------------------------------------------
    # Build canonical records
    # --------------------------------------------------------

    for article_identity, records in grouped.items():

        statuses = determine_status(records)

        for record, status_info in zip(
            records,
            statuses,
        ):

            article = normalize_article(
                record["article"]
            )

            article_suffix = (
                record.get("article_suffix")
                or ""
            ).strip() or None

            if article_suffix:
                article_label = (
                    f"{article} {article_suffix}"
                )
            else:
                article_label = article

            # Stable machine-readable article identity.
            #
            # Examples:
            #
            # 218
            # 218_mokarrar

            if article_suffix == "مکرر":
                article_key = (
                    f"{article}_mokarrar"
                )
            elif article_suffix:
                article_key = (
                    f"{article}_"
                    f"{article_suffix}"
                )
            else:
                article_key = article

            version = record.get("version")

            item = {
                "id": (
                    f"{LAW_ID}_"
                    f"{article_key}_"
                    f"{status_info['status']}_"
                    f"{status_info['index']}"
                ),

                "law_id": LAW_ID,

                "law_name": LAW_NAME,

                "category": CATEGORY,

                # Base article number.
                "article": article,

                # Optional legal suffix such as مکرر.
                "article_suffix": article_suffix,

                # Human-readable canonical identity.
                #
                # Example:
                # 218 مکرر
                "article_label": article_label,

                # Machine-readable unique identity.
                #
                # Example:
                # 218_mokarrar
                "article_key": article_key,

                # Original Persian numbering.
                "article_persian": str(
                    record["article"]
                ),

                "version": version,

                "version_type": (
                    status_info["version_type"]
                ),

                "version_date": (
                    status_info["version_date"]
                ),

                "status": (
                    status_info["status"]
                ),

                "source": LAW_ID,

                "text": record["text"],

                "text_normalized": normalize_text(
                    record["text"]
                ),
            }

            canonical.append(item)

    # --------------------------------------------------------
    # Stable legal ordering
    # --------------------------------------------------------

    canonical.sort(
        key=lambda x: (
            int(x["article"]),

            # Base article before its مکرر counterpart.
            1 if x.get(
                "article_suffix"
            ) else 0,

            x["version_date"]
            or "0000/00/00",
        )
    )

    return canonical


# ============================================================
# Validation
# ============================================================

def validate_dataset(dataset):

    print()
    print("=" * 70)
    print("VALIDATION")
    print("=" * 70)

    total = len(dataset)

    statuses = defaultdict(int)
    version_types = defaultdict(int)
    articles = defaultdict(list)

    for item in dataset:
        statuses[item["status"]] += 1
        version_types[item["version_type"]] += 1
        articles[item["article_key"]].append(item)

    print(f"Total records: {total}")
    print(
        f"Unique article identities: "
        f"{len(articles)}"
    )

    print()
    print("Statuses:")

    for status, count in sorted(statuses.items()):
        print(f"  {status}: {count}")

    print()
    print("Version types:")

    for version_type, count in sorted(version_types.items()):
        print(f"  {version_type}: {count}")

    # --------------------------------------------------------
    # Current count
    # --------------------------------------------------------

    articles_with_current = 0
    articles_without_current = []

    for article, records in articles.items():

        current_records = [
            x for x in records
            if x["status"] == "current"
        ]

        if current_records:
            articles_with_current += 1
        else:
            articles_without_current.append(article)

    print()
    print(
        "Article identities with current version: "
        f"{articles_with_current}"
    )

    if articles_without_current:
        print()
        print(
            "Article identities WITHOUT current version:"
        )
        print(
            "  ",
            ", ".join(articles_without_current)
        )

    # --------------------------------------------------------
    # Multiple current records
    # --------------------------------------------------------

    multiple_current = []

    for article, records in articles.items():

        current_count = sum(
            x["status"] == "current"
            for x in records
        )

        if current_count > 1:
            multiple_current.append(article)

    print()

    if multiple_current:
        print("WARNING: Multiple current records:")
        print("  ", ", ".join(multiple_current))
    else:
        print("No articles have multiple current records.")

    # --------------------------------------------------------
    # Unknown version types
    # --------------------------------------------------------

    unknown_versions = [
        x for x in dataset
        if x["version_type"] == "unknown"
    ]

    print()

    if unknown_versions:
        print(
            f"WARNING: Unknown version formats: "
            f"{len(unknown_versions)}"
        )

        for item in unknown_versions[:20]:
            print(
                f"  Article {item['article']}: "
                f"{item['version']!r}"
            )

    else:
        print("No unknown version formats.")

    print()
    print("=" * 70)


# ============================================================
# Main
# ============================================================

def main():

    print("Loading dataset...")

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Input records: {len(data)}")

    dataset = build_dataset(data)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            dataset,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print(f"Canonical dataset written to:")
    print(OUTPUT_PATH)

    validate_dataset(dataset)


if __name__ == "__main__":
    main()
