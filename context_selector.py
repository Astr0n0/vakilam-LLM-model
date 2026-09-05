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

QUESTION:

{query}


CANDIDATES:

{context}


وظیفه:

ابتدا سؤال را به تمام بخش‌های صریح و مستقل آن تقسیم کنید.

سپس برای هر بخش سؤال، فقط CANDIDATE یا CANDIDATEهایی را انتخاب کنید
که متن آنها مستقیماً همان بخش را پاسخ می‌دهد.

قواعد بسیار مهم:

1. هیچ بخش صریح سؤال نباید بدون Source باقی بماند.

2. صرف مرتبط بودن یک ماده با موضوع کلی سؤال کافی نیست.

3. اگر متن یک ماده فقط بگوید موضوع برای «اتخاذ تصمیم نهایی» به دادگاه
منعکس می‌شود، این به تنهایی پاسخ سؤال «دادگاه چه اقدامی انجام می‌دهد؟» نیست.

برای پاسخ به «چه اقدامی انجام می‌دهد؟» باید Sourceای انتخاب شود که خود
اقدام دادگاه را صریحاً بیان کند.

4. اگر سؤال چندبخشی است، برای هر بخش جداگانه Source لازم را پیدا کنید.

5. اگر یک ماده فقط بخش اول سؤال را پاسخ می‌دهد، آن را برای بخش دوم
کافی تلقی نکنید.

6. مواد مربوط به حالت متفاوت از حالت مطرح‌شده در سؤال را انتخاب نکنید.

7. اگر سؤال درباره «طلاق توافقی» است، ماده‌ای که صریحاً
«به جز طلاق توافقی» می‌گوید برای همان بخش قابل انتخاب نیست.

8. Sourceهای مربوط به مراحل فرعی، ثبت، اجرای حکم یا موضوعات بعدی را
انتخاب نکنید مگر اینکه خود سؤال آن مرحله را پرسیده باشد.

9. انتخاب نهایی باید حداقلی باشد، اما فقط بعد از اینکه همه بخش‌های سؤال
پوشش داده شده‌اند.

10. هر Candidate انتخاب‌شده باید حداقل یک بخش مشخص از سؤال را مستقیماً
پاسخ دهد.

خروجی فقط JSON معتبر با این ساختار باشد:

{{
  "question_parts": [
    {{
      "part": "بخش اول سؤال",
      "selected_candidates": [1]
    }},
    {{
      "part": "بخش دوم سؤال",
      "selected_candidates": [2]
    }}
  ],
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