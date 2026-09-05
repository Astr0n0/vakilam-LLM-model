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
    QUESTION:

    {query}


    ANSWER:

    {answer}


    فقط دو چیز را بررسی کن:

    1. COVERAGE
    آیا ANSWER تمام بخش‌های صریح QUESTION را پاسخ داده است؟

    2. IRRELEVANCE
    آیا ANSWER حکم، شرط، حالت یا شاخه‌ای را اضافه کرده که QUESTION
    درباره آن نپرسیده است؟

    قواعد:

    - اگر حتی یک بخش صریح QUESTION پاسخ داده نشده باشد،
    آن را در missing_points ثبت کن.

    - اگر حتی یک حکم یا شاخه مستقل خارج از محدوده QUESTION
    در ANSWER آمده باشد، آن را در irrelevant_points ثبت کن.

    - اگر QUESTION درباره یک حالت خاص است،
    ANSWER فقط باید همان حالت را پاسخ دهد.

    - مثال:
    اگر QUESTION فقط درباره «طلاق توافقی» است،
    احکام مربوط به «درخواست زوجه» یا «درخواست زوج»
    نامرتبط هستند مگر اینکه QUESTION آنها را نیز پرسیده باشد.

    - اطلاعات می‌تواند از نظر حقوقی صحیح باشد ولی همچنان
    نسبت به QUESTION نامرتبط باشد.

    - فقط relevance و coverage را بررسی کن.
    صحت حقوقی و صحت استناد را بررسی نکن.

    valid فقط وقتی true است که:
    - missing_points خالی باشد.
    - irrelevant_points خالی باشد.

    خروجی فقط JSON معتبر:

    {{
    "valid": true,
    "missing_points": [],
    "irrelevant_points": []
    }}

    یا:

    {{
    "valid": false,
    "missing_points": [
        "بخش پاسخ‌داده‌نشده"
    ],
    "irrelevant_points": [
        "حکم یا شاخه نامرتبط"
    ]
    }}

    هیچ متن دیگری تولید نکن.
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

    scope_prompt = f"""
    QUESTION:

    {query}


    ANSWER:

    {answer}


    فقط Scope را بررسی کن.

    بررسی کن آیا ANSWER درباره حالت، شرط، شخص، درخواست یا شاخه حقوقی‌ای
    صحبت کرده که QUESTION آن را نپرسیده است.

    قواعد:

    1. حالت‌ها و شرایطی را که QUESTION صریحاً درباره آنهاست مشخص کن.

    2. ANSWER را جمله‌به‌جمله بررسی کن.

    3. اگر ANSWER یک شاخه شرطی مستقل اضافه کرده که در QUESTION وجود ندارد،
    scope_drift باید true باشد.

    4. عبارت‌هایی مانند:
    «اگر»
    «در صورتی که»
    «به درخواست»
    «در صورت درخواست»
    را به‌عنوان شاخه شرطی احتمالی دقیق بررسی کن.

    5. اگر QUESTION فقط درباره یک حالت مشخص است،
    اضافه کردن حکم حالت دیگری scope drift است،
    حتی اگر آن حکم از نظر حقوقی صحیح باشد.

    فقط Scope را بررسی کن.

    خروجی فقط JSON معتبر:

    {{
    "scope_drift": true,
    "irrelevant_points": [
        "شاخه یا حکم خارج از محدوده سؤال"
    ]
    }}

    یا:

    {{
    "scope_drift": false,
    "irrelevant_points": []
    }}
    """

    scope_response = ollama.chat(
        model=VALIDATOR_MODEL,
        messages=[
            {
                "role": "user",
                "content": scope_prompt
            }
        ],
        options={
            "temperature": 0
        }
    )

    scope_raw_output = scope_response[
        "message"
    ][
        "content"
    ].strip()

    scope_decision = extract_json_object(
        scope_raw_output
    )

    missing_points = decision.get(
        "missing_points",
        []
    )

    irrelevant_points = decision.get(
        "irrelevant_points",
        []
    )

    if isinstance(
        scope_decision,
        dict
    ):
        scope_irrelevant = (
            scope_decision.get(
                "irrelevant_points",
                []
            )
        )

        if not isinstance(
            scope_irrelevant,
            list
        ):
            scope_irrelevant = []

        if (
            scope_decision.get(
                "scope_drift"
            ) is True
        ):
            for item in scope_irrelevant:
                if (
                    item
                    and item
                    not in irrelevant_points
                ):
                    irrelevant_points.append(
                        item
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