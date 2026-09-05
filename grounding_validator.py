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
        .replace("ى", "ی")
        .replace("ك", "ک")
        .replace("\u200c", " ")
        .replace("\u200f", "")
        .replace("\u200e", "")
        .replace("\u0640", "")
        .replace("\xa0", " ")
    )

    # Remove Markdown formatting.
    text = re.sub(
        r"[*_`]+",
        "",
        text
    )

    # Normalize punctuation differences.
    text = re.sub(
        r"[،,:؛;.!؟?«»\"'()\[\]{}]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def build_grounding_context(sources):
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

    return "\n".join(parts)


def build_source_map(sources):
    """
    Map:

        (law_id, article_key)
            ->
        [documents]
    """

    source_map = {}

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

        if (
            not law_id
            or not article_key
        ):
            continue

        identity = (
            str(law_id),
            str(article_key)
        )

        document = source.get(
            "document",
            ""
        )

        if not document:
            continue

        source_map.setdefault(
            identity,
            []
        ).append(
            document
        )

    return source_map


def evidence_exists(
    evidence_quote,
    identity,
    source_map
):
    """
    Verify that the evidence quoted by the
    validator actually exists in the cited
    law/article source.
    """

    if not evidence_quote:
        return False

    if not identity:
        return False

    documents = source_map.get(
        identity,
        []
    )

    if not documents:
        return False

    normalized_quote = normalize_text(
        evidence_quote
    )

    if not normalized_quote:
        return False

    for document in documents:
        normalized_document = (
            normalize_text(
                document
            )
        )

        if (
            normalized_quote
            in normalized_document
        ):
            return True

    return False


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


def recover_exact_evidence(
    claim,
    identity,
    source_map
):
    """
    Ask the validator model to extract one
    exact contiguous quote from the source.

    The returned quote is still verified
    deterministically by Python.
    """

    if not identity:
        return ""

    documents = source_map.get(
        identity,
        []
    )

    if not documents:
        return ""

    source_text = "\n\n".join(
        documents
    )

    law_id, article_key = identity

    prompt = f"""
فقط یک عبارت عیناً موجود در SOURCE استخراج کن که ادعای زیر را
مستقیماً پشتیبانی می‌کند.

هیچ بازنویسی، خلاصه‌سازی، اصلاح نگارشی یا تغییر فعل مجاز نیست.

CLAIM:
{claim}

LAW ID:
{law_id}

ARTICLE KEY:
{article_key}

SOURCE:
{source_text}

قواعد:

1. خروجی باید یک substring پیوسته و عیناً کپی‌شده از SOURCE باشد.
2. حتی یک کلمه را تغییر نده.
3. علائم و افعال را بازنویسی نکن.
4. اگر هیچ شاهد مستقیمی وجود ندارد، فقط رشته خالی برگردان.

خروجی فقط JSON معتبر باشد:

{{
  "evidence_quote": "عبارت عیناً کپی‌شده"
}}

یا:

{{
  "evidence_quote": ""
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
        return ""

    evidence_quote = str(
        decision.get(
            "evidence_quote",
            ""
        )
        or ""
    ).strip()

    if not evidence_quote:
        return ""

    if evidence_exists(
        evidence_quote,
        identity,
        source_map
    ):
        return evidence_quote

    return ""

# =========================
# Grounding Validation
# =========================

def validate_grounding(
    answer,sources
):
    """
    Evidence-based legal grounding.

    Every substantive legal claim must have:

        law_id
        article_key
        exact evidence_quote

    The quoted evidence is then verified
    deterministically against the actual
    retrieved source.
    """

    if not answer:
        return {
            "valid": False,
            "claims": [],
            "unsupported_claims": [],
            "reason": "empty_answer",
            "raw_decision": None
        }

    if not sources:
        return {
            "valid": False,
            "claims": [],
            "unsupported_claims": [],
            "reason": "no_sources",
            "raw_decision": None
        }

    context = build_grounding_context(
        sources
    )

    source_map = build_source_map(
        sources
    )

    prompt = f"""
شما یک ارزیاب بسیار سخت‌گیر Grounding برای پاسخ حقوقی هستید.

وظیفه شما این است که تمام ادعاهای حقوقی substantive موجود در ANSWER را
جداگانه بررسی کنید.

فقط SOURCEهای ارائه‌شده معتبر هستند.
هیچ دانش حقوقی بیرونی استفاده نکنید.

SOURCEها:

{context}


ANSWER:

{answer}


قواعد بسیار مهم:

1. پاسخ را به ادعاهای حقوقی مستقل تقسیم کنید.

2. هر ادعا فقط زمانی SUPPORTED است که معنای همان ادعا مستقیماً
از متن یک SOURCE قابل اثبات باشد.

3. مرتبط بودن موضوعی کافی نیست.

4. استنباط، نتیجه‌گیری، اثر حقوقی جدید یا توضیحی که متن SOURCE
صریحاً بیان نکرده است UNSUPPORTED است.

5. عبارت‌هایی مانند:
«بنابراین»
«در نتیجه»
«به این معناست که»
«یعنی»
به خودی خود مجوز نتیجه‌گیری نیستند.

اگر نتیجه بعد از این عبارات مستقیماً در SOURCE نیامده باشد،
آن ادعا UNSUPPORTED است.

6. مثال مهم:

اگر SOURCE فقط بگوید:
«موضوع جهت اتخاذ تصمیم نهایی به دادگاه منعکس می‌شود»

این عبارت به تنهایی اثبات نمی‌کند که:
«دادگاه تصمیم نهایی را براساس توافق طرفین اتخاذ می‌کند»

مگر اینکه خود SOURCE این حکم را صریحاً بیان کرده باشد.

7. اگر یک ماده چند حالت شرطی دارد، حکم یک شاخه را به شاخه دیگر
نسبت ندهید.

8. اگر ANSWER چیزی را انکار کند که SOURCE صریحاً بیان کرده است،
آن ادعا UNSUPPORTED است.

9. برای هر ادعایی که SUPPORTED می‌دانید باید:

- law_id دقیق SOURCE
- article_key دقیق SOURCE
- یک evidence_quote عیناً کپی‌شده از متن همان SOURCE

ارائه کنید.

10. evidence_quote باید یک قطعه پیوسته و عیناً موجود در SOURCE باشد.

حق ندارید evidence_quote را بازنویسی، خلاصه یا تفسیر کنید.

11. اگر هیچ عبارت مستقیمی در SOURCE برای اثبات ادعا پیدا نمی‌کنید،
supported باید false باشد و evidence_quote باید رشته خالی باشد.

12. فقط ادعاهای substantive حقوقی را بررسی کنید؛
تیترها، عبارات انتقالی و جمله‌های صرفاً نگارشی را Claim مستقل ندانید.

خروجی فقط JSON معتبر با این ساختار باشد:

{{
  "valid": false,
  "claims": [
    {{
      "claim": "ادعای حقوقی موجود در پاسخ",
      "supported": true,
      "law_id": "family_law",
      "article_key": "25",
      "evidence_quote": "عبارت عیناً کپی‌شده از Source",
      "reason": ""
    }},
    {{
      "claim": "ادعای حقوقی پشتیبانی‌نشده",
      "supported": false,
      "law_id": null,
      "article_key": null,
      "evidence_quote": "",
      "reason": "این نتیجه مستقیماً در منابع بیان نشده است"
    }}
  ]
}}

اگر همه ادعاها مستقیماً پشتیبانی شدند:

"valid": true

وگرنه:

"valid": false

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
            "claims": [],
            "unsupported_claims": [],
            "reason": "invalid_validator_output",
            "raw_decision": raw_output
        }

    raw_claims = decision.get(
        "claims",
        []
    )

    if not isinstance(
        raw_claims,
        list
    ):
        return {
            "valid": False,
            "claims": [],
            "unsupported_claims": [],
            "reason": "invalid_claims_output",
            "raw_decision": decision
        }

    checked_claims = []
    unsupported_claims = []

    for item in raw_claims:

        if not isinstance(
            item,
            dict
        ):
            continue

        claim = str(
            item.get(
                "claim",
                ""
            )
        ).strip()

        model_supported = (
            item.get(
                "supported"
            )
            is True
        )

        law_id = item.get(
            "law_id"
        )

        article_key = item.get(
            "article_key"
        )

        evidence_quote = str(
            item.get(
                "evidence_quote",
                ""
            )
            or ""
        ).strip()

        reason = str(
            item.get(
                "reason",
                ""
            )
            or ""
        ).strip()

        identity = None

        if (
            law_id is not None
            and article_key is not None
        ):
            identity = (
                str(law_id),
                str(article_key)
            )

        evidence_verified = False

        if model_supported:
            evidence_verified = (
                evidence_exists(
                    evidence_quote,
                    identity,
                    source_map
                )
            )

            # The validator may correctly identify
            # support but accidentally paraphrase
            # the evidence quote. In that case,
            # make one strict extraction attempt.
            if not evidence_verified:
                recovered_evidence = (
                    recover_exact_evidence(
                        claim,
                        identity,
                        source_map
                    )
                )

                if recovered_evidence:
                    evidence_quote = (
                        recovered_evidence
                    )

                    evidence_verified = True

        supported = (
            model_supported
            and evidence_verified
        )

        if (
            model_supported
            and not evidence_verified
        ):
            reason = (
                "validator_marked_supported_"
                "but_evidence_not_verified"
            )

        result = {
            "claim": claim,
            "supported": supported,
            "law_id": law_id,
            "article_key": article_key,
            "evidence_quote":
                evidence_quote,
            "evidence_verified":
                evidence_verified,
            "reason": reason
        }

        checked_claims.append(
            result
        )

        if not supported:
            unsupported_claims.append(
                result
            )

    # A legal answer with no detected claims
    # must not silently pass.
    if not checked_claims:
        return {
            "valid": False,
            "claims": [],
            "unsupported_claims": [],
            "reason": "no_claims_detected",
            "raw_decision": decision
        }

    valid = (
        decision.get("valid") is True
        and not unsupported_claims
    )

    return {
        "valid": valid,
        "claims": checked_claims,
        "unsupported_claims":
            unsupported_claims,
        "reason": None,
        "raw_decision": decision
    }