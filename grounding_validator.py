import json
import re

import ollama

from retrieve import normalize_digits


# =========================
# Configuration
# =========================

VALIDATOR_MODEL = "qwen3:8b"


# =========================
# Helpers
# =========================

def normalize_text(text):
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

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def build_grounding_context(sources):
    """
    Build a law-aware source context.

    Sources are identified by:

        law_id + article_key
    """

    parts = []

    for i, source in enumerate(
        sources,
        start=1
    ):
        metadata = source.get(
            "metadata",
            {}
        )

        law_name = metadata.get(
            "law_name",
            "unknown"
        )

        law_id = metadata.get(
            "law_id",
            "unknown"
        )

        article_label = metadata.get(
            "article_label",
            metadata.get(
                "article",
                "unknown"
            )
        )

        article_key = metadata.get(
            "article_key",
            metadata.get(
                "article",
                "unknown"
            )
        )

        status = metadata.get(
            "status",
            "unknown"
        )

        document = source.get(
            "document",
            ""
        )

        parts.append(
            f"""
[SOURCE {i}]

Law: {law_name}
Law ID: {law_id}
Article: {article_label}
Article key: {article_key}
Status: {status}

Text:
{document}
"""
        )

    return "\n".join(
        parts
    )


def extract_json_object(text):
    """
    Extract a JSON object from model output.
    """

    if not text:
        return None

    text = text.strip()

    # Remove optional Markdown fences.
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
        return json.loads(
            text
        )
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


# =========================
# Grounding Validation
# =========================

def validate_grounding(
    answer,
    sources
):
    """
    Validate whether substantive legal claims
    in the generated answer are directly
    supported by the supplied legal sources.

    The validator must not use outside legal
    knowledge.

    Returns:

        {
            "valid": bool,
            "unsupported_claims": [...],
            "reason": str | None,
            "raw_decision": dict | None
        }
    """

    if not answer:
        return {
            "valid": False,
            "unsupported_claims": [],
            "reason": "empty_answer",
            "raw_decision": None
        }

    if not sources:
        return {
            "valid": False,
            "unsupported_claims": [],
            "reason": "no_sources",
            "raw_decision": None
        }

    context = build_grounding_context(
        sources
    )

    prompt = f"""
شما یک ارزیاب سخت‌گیر Grounding برای پاسخ حقوقی هستید.

وظیفه شما فقط این است که بررسی کنید آیا تمام ادعاهای حقوقی موجود در ANSWER
مستقیماً توسط SOURCEهای ارائه‌شده پشتیبانی می‌شوند یا خیر.

هیچ دانش حقوقی خارج از SOURCEها استفاده نکنید.

SOURCEها:

{context}


ANSWER:

{answer}


قواعد ارزیابی:

1. هر ادعای حقوقی باید مستقیماً از متن یکی از SOURCEها قابل اثبات باشد.

2. صرف مرتبط بودن یک SOURCE با موضوع کافی نیست.
ادعای پاسخ باید واقعاً توسط متن SOURCE پشتیبانی شود.

3. اگر پاسخ چیزی را انکار کند که SOURCE صریحاً بیان کرده است،
آن ادعاUNSUPPORTED است.

4. اگر پاسخ شرط‌ها یا شاخه‌های یک ماده را با هم ترکیب کند،
در حالی که متن SOURCE چنین ترکیبی را بیان نکرده است،
آن ادعا UNSUPPORTED است.

5. اگر حکم مربوط به یک حالت خاص به حالت دیگری نسبت داده شود،
آن ادعا UNSUPPORTED است.

6. اگر پاسخ نتیجه، تفسیر یا اثر حقوقی جدیدی اضافه کند که مستقیماً
در SOURCE وجود ندارد، آن ادعا UNSUPPORTED است.

7. اگر پاسخ بگوید موضوعی در منبع وجود ندارد ولی متن SOURCE
صریحاً آن موضوع را بیان کرده باشد، آن ادعا UNSUPPORTED است.

8. شماره ماده و نام قانون نیز باید با SOURCE مربوط هماهنگ باشد.

9. توضیحات صرفاً زبانی که هیچ حکم حقوقی جدیدی اضافه نمی‌کنند
می‌توانند SUPPORTED محسوب شوند.

10. فقط بر اساس SOURCEهای بالا تصمیم بگیرید.

خروجی باید فقط JSON معتبر با این ساختار باشد:

{{
  "valid": true,
  "unsupported_claims": []
}}

یا:

{{
  "valid": false,
  "unsupported_claims": [
    {{
      "claim": "متن یا خلاصه دقیق ادعای مشکل‌دار",
      "reason": "دلیل کوتاه اینکه چرا مستقیماً توسط منابع پشتیبانی نمی‌شود"
    }}
  ]
}}

هیچ متن دیگری خارج از JSON تولید نکن.
"""

    response = ollama.chat(
        model=VALIDATOR_MODEL,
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
        return {
            "valid": False,
            "unsupported_claims": [],
            "reason": "invalid_validator_output",
            "raw_decision": raw_output
        }

    valid = (
        decision.get(
            "valid"
        )
        is True
    )

    unsupported_claims = (
        decision.get(
            "unsupported_claims",
            []
        )
    )

    if not isinstance(
        unsupported_claims,
        list
    ):
        unsupported_claims = []

    if unsupported_claims:
        valid = False

    return {
        "valid": valid,
        "unsupported_claims":
            unsupported_claims,
        "reason": None,
        "raw_decision": decision
    }