import json
import re

import ollama


# =========================
# Configuration
# =========================

SELECTOR_MODEL = "qwen3:8b"

DEFAULT_CANDIDATE_TOP_K = 8


# =========================
# Helpers
# =========================

def extract_json_object(text):
    """
    Extract a JSON object from model output.
    """

    if not text:
        return None

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if (
        start == -1
        or end == -1
        or end <= start
    ):
        return None

    try:
        return json.loads(
            text[start:end + 1]
        )
    except json.JSONDecodeError:
        return None


def source_identity(result):
    """
    Return the canonical multi-law identity:

        (law_id, article_key)
    """

    metadata = result.get(
        "metadata",
        {}
    )

    law_id = metadata.get(
        "law_id"
    )

    article_key = metadata.get(
        "article_key"
    )

    if not law_id or not article_key:
        return None

    return (
        str(law_id),
        str(article_key)
    )


def group_candidates(results):
    """
    Group multiple chunks belonging to the
    same law/article identity.

    Retrieval order is preserved.
    """

    groups = []
    index_by_identity = {}

    for result in results:

        identity = source_identity(
            result
        )

        if identity is None:
            continue

        metadata = result.get(
            "metadata",
            {}
        )

        if identity not in index_by_identity:

            group = {
                "identity": identity,
                "law_id": metadata.get(
                    "law_id"
                ),
                "law_name": metadata.get(
                    "law_name"
                ),
                "article_label": metadata.get(
                    "article_label",
                    metadata.get(
                        "article"
                    )
                ),
                "article_key": metadata.get(
                    "article_key"
                ),
                "results": [],
                "documents": [],
            }

            index_by_identity[
                identity
            ] = len(groups)

            groups.append(
                group
            )

        group = groups[
            index_by_identity[
                identity
            ]
        ]

        group["results"].append(
            result
        )

        document = result.get(
            "document",
            ""
        )

        if (
            document
            and document not in group["documents"]
        ):
            group[
                "documents"
            ].append(
                document
            )

    return groups


def build_selector_context(groups):
    """
    Build compact candidate context for
    source selection.
    """

    parts = []

    for index, group in enumerate(
        groups,
        start=1
    ):

        text = "\n".join(
            group["documents"]
        )

        parts.append(
            f"""
[CANDIDATE {index}]

Law: {group['law_name']}
Law ID: {group['law_id']}
Article: {group['article_label']}
Article key: {group['article_key']}

Text:
{text}
"""
        )

    return "\n".join(
        parts
    )


# =========================
# Context Selection
# =========================

def select_context_sources(
    query,
    results,
    candidate_top_k=DEFAULT_CANDIDATE_TOP_K
):
    """
    Select the minimum set of retrieved
    legal sources required to answer the
    user's question.

    Selection happens at:

        law_id + article_key

    If a selected article contains multiple
    retrieved chunks, all of those chunks
    are returned.
    """

    if not results:return []

    candidate_results = results[
        :candidate_top_k
    ]

    groups = group_candidates(
        candidate_results
    )

    if not groups:
        return []

    if len(groups) == 1:
        return groups[0][
            "results"
        ]

    context = build_selector_context(
        groups
    )

    prompt = f"""
شما فقط مسئول انتخاب منابع قانونی لازم برای پاسخ به سؤال کاربر هستید.

نباید به سؤال پاسخ دهید.
نباید حکم حقوقی جدیدی تولید کنید.

وظیفه شما فقط انتخاب حداقل CANDIDATEهای لازم است.

QUESTION:

{query}


CANDIDATES:

{context}


قواعد انتخاب:

1. فقط موادی را انتخاب کنید که مستقیماً برای پاسخ به سؤال لازم هستند.

2. صرف مرتبط بودن یک ماده با موضوع کلی سؤال، دلیل انتخاب آن نیست.

3. اگر یک ماده به تنهایی پاسخ کامل می‌دهد، فقط همان ماده را انتخاب کنید.

4. اگر سؤال چند بخش مستقل دارد و پاسخ کامل نیازمند چند ماده است،
تمام مواد ضروری برای پوشش آن بخش‌ها را انتخاب کنید.

5. مواد مربوط به حالت متفاوت از حالت مطرح‌شده در سؤال را انتخاب نکنید.

6. مواد مربوط به مراحل بعدی، موضوعات فرعی یا احکام مشابه ولی غیرضروری
را انتخاب نکنید.

7. اگر سؤال درباره «طلاق توافقی» است، ماده‌ای که صریحاً
«به جز طلاق توافقی» می‌گوید، نباید برای پاسخ به همان موضوع انتخاب شود.

8. انتخاب باید حداقلی باشد.
هیچ منبع اضافی را صرفاً برای کامل‌تر به نظر رسیدن پاسخ انتخاب نکنید.

9. ترتیب رتبه Retrieval را در نظر بگیرید، اما فقط رتبه بالا بودن
به تنهایی دلیل انتخاب نیست.

10. فقط شماره CANDIDATEها را برگردانید.

خروجی باید فقط JSON معتبر با این ساختار باشد:

{{
  "selected_candidates": [1, 2]
}}

هیچ متن دیگری خارج از JSON تولید نکن.
"""

    response = ollama.chat(
        model=SELECTOR_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0
        }
    )

    raw_output = response[
        "message"
    ][
        "content"
    ].strip()

    decision = extract_json_object(
        raw_output
    )

    if not isinstance(
        decision,
        dict
    ):
        return []

    selected = decision.get(
        "selected_candidates",
        []
    )

    if not isinstance(
        selected,
        list
    ):
        return []

    selected_indexes = []

    for item in selected:

        try:
            candidate_number = int(
                item
            )

        except (
            TypeError,
            ValueError
        ):
            continue

        if (
            1 <= candidate_number
            <= len(groups)
        ):
            selected_indexes.append(
                candidate_number - 1
            )

    # Remove duplicates while preserving
    # selector order.
    selected_indexes = list(
        dict.fromkeys(
            selected_indexes
        )
    )

    if not selected_indexes:
        return []

    selected_results = []

    for index in selected_indexes:

        selected_results.extend(
            groups[index][
                "results"
            ]
        )

    return selected_results