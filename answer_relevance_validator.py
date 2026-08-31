import json
import re

import ollama


# =========================
# Configuration
# =========================

VALIDATOR_MODEL = "qwen3:8b"


# =========================
# Helpers
# =========================

def extract_json_object(text):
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


# =========================
# Relevance Validation
# =========================

def validate_answer_relevance(
    query,
    answer
):
    """
    Check whether the generated answer
    actually answers the user's question
    and covers all explicitly requested
    parts without drifting to unrelated
    legal issues.
    """

    if not query:
        return {
            "valid": False,
            "reason": "empty_query",
            "missing_points": [],
            "irrelevant_points": [],
            "raw_decision": None
        }

    if not answer:
        return {
            "valid": False,
            "reason": "empty_answer",
            "missing_points": [],
            "irrelevant_points": [],
            "raw_decision": None
        }

    prompt = f"""
شما یک ارزیاب سخت‌گیر کیفیت پاسخ هستید.

فقط بررسی کنید که ANSWER واقعاً به QUESTION پاسخ داده است یا خیر.

QUESTION:

{query}


ANSWER:

{answer}


قواعد:

1. تمام بخش‌های صریح سؤال باید در پاسخ پوشش داده شوند.

2. اگر سؤال چندبخشی است، پاسخ باید به همه بخش‌های آن جواب بدهد.

3. پاسخ نباید به جای سؤال اصلی روی موضوعات فرعی یا متفاوت تمرکز کند.

4. وجود اطلاعات حقوقی صحیح ولی نامرتبط با سؤال، پاسخ را معتبر نمی‌کند.

5. اگر پاسخ از پاسخ مستقیم به سؤال اجتناب کند و فقط اطلاعات جانبی بدهد،
آن را نامعتبر بدانید.

6. اگر سؤال درباره یک حالت خاص است، پاسخ نباید عمدتاً درباره حالت دیگری باشد.

7. اگر سؤال می‌پرسد «چه اقدامی انجام می‌شود»، پاسخ باید آن اقدام را صریحاً بیان کند.

8. اگر سؤال شامل دو درخواست مانند «به کجا ارجاع می‌شود» و
«در نهایت دادگاه چه می‌کند» است، هر دو باید صریحاً پاسخ داده شوند.

9. فقط relevance و coverage را ارزیابی کنید.
درستی حقوقی و صحت استناد در Validatorهای جداگانه بررسی می‌شوند.

خروجی فقط JSON معتبر باشد.

اگر پاسخ کافی است:

{{
  "valid": true,
  "missing_points": [],
  "irrelevant_points": []
}}

اگر کافی نیست:

{{
  "valid": false,
  "missing_points": [
    "بخش یا نکته‌ای از سؤال که پاسخ داده نشده است"
  ],
  "irrelevant_points": [
    "موضوع مهم نامرتبطی که پاسخ به جای سؤال روی آن تمرکز کرده است"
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
            "reason": "invalid_validator_output",
            "missing_points": [],
            "irrelevant_points": [],
            "raw_decision": raw_output
        }

    missing_points = decision.get(
        "missing_points",
        []
    )

    irrelevant_points = decision.get(
        "irrelevant_points",
        []
    )

    if not isinstance(
        missing_points,
        list
    ):
        missing_points = []

    if not isinstance(
        irrelevant_points,
        list
    ):
        irrelevant_points = []

    valid = (
        decision.get("valid") is True
        and not missing_points
        and not irrelevant_points
    )
    return {
        "valid": valid,
        "reason": None,
        "missing_points": missing_points,
        "irrelevant_points": irrelevant_points,
        "raw_decision": decision
    }