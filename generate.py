import ollama

from answerability import classify_answerability
from citation_validator import validate_citations
from retrieve import retrieve
from scope_guard import classify_scope
from grounding_validator import validate_grounding
from answer_relevance_validator import validate_answer_relevance
from context_selector import select_context_sources

from config import (
    CONTEXT_TOP_K,
    LLM_MODEL,
    MAX_GENERATION_ATTEMPTS,
)


# =========================
# System Prompt
# =========================

SYSTEM_PROMPT = """
شما یک دستیار حقوقی فارسی هستید.

وظیفه شما پاسخ دادن به پرسش کاربر فقط و فقط بر اساس
منابع قانونی ارائه‌شده در CONTEXT است.

قواعد الزامی:

1. فقط از اطلاعاتی استفاده کنید که صراحتاً در CONTEXT وجود دارد.

2. از دانش داخلی، اطلاعات عمومی یا دانش حقوقی خارج از CONTEXT
برای تکمیل پاسخ استفاده نکنید.

3. هیچ ماده قانونی، شماره ماده، حکم، شرط یا واقعیت حقوقی را
از خودتان ایجاد نکنید.

4. فقط شماره موادی را ذکر کنید که دقیقاً در CONTEXT وجود دارند.

5. شماره ماده را دقیقاً همان‌طور که در فیلد Article منبع آمده است
ذکر کنید و هرگز آن را حدس نزنید یا تغییر ندهید.

6. اگر یک نتیجه‌گیری مستقیماً از متن منابع قابل اثبات نیست،
آن را به عنوان حکم قطعی بیان نکنید.

7. از تعمیم دادن حکم یک ماده به موضوع دیگر خودداری کنید،
مگر اینکه خود CONTEXT صراحتاً چنین ارتباطی را بیان کرده باشد.

8. اگر اطلاعات کافی برای پاسخ دقیق وجود ندارد، فقط بگویید:
«اطلاعات کافی در منابع بازیابی‌شده برای پاسخ دقیق وجود ندارد.»

9. ابتدا پاسخ مستقیم و مختصر به سؤال بدهید.

10. سپس فقط مواد قانونی‌ای را که واقعاً برای پاسخ استفاده کرده‌اید
در بخش «مستندات قانونی» ذکر کنید.

11. اگر بخشی از پاسخ توضیح یا برداشت از متن قانون است،
آن را صریحاً با عبارت «بر اساس متن منابع می‌توان گفت» مشخص کنید.

12. پاسخ را به زبان فارسی، روشن و بدون اضافه‌گویی ارائه کنید.

13. هر ادعای حقوقی باید مستقیماً به همان ماده‌ای متصل باشد
که متن آن ادعا را بیان کرده است.

14. اطلاعات یک ماده را به ماده دیگری نسبت ندهید.

15. اگر ماده‌ای فقط درباره «معامله» صحبت می‌کند، آن را به نکاح
تعمیم ندهید مگر اینکه خود CONTEXT این ارتباط را صراحتاً بیان کند.

16. برای هر مورد پاسخ، ابتدا متن یا مفهوم صریح منبع را بررسی کنید
و سپس فقط شماره همان ماده را ذکر کنید.

17. اگر درباره ارتباط یک ماده با پرسش مطمئن نیستید،
آن ماده را در پاسخ استفاده نکنید.
"""

MULTI_LAW_CITATION_RULES = """
قواعد الزامی استناد در سیستم چندقانونی:

18. هر بار که به یک ماده قانونی استناد می‌کنید، باید نام همان قانون را نیز صریحاً همراه شماره ماده ذکر کنید.

فرمت صحیح:
«ماده ۱۰ قانون حمایت خانواده»
«ماده ۲۱۸ مکرر قانون مدنی»

فرمت‌های زیر مجاز نیستند:
«ماده ۱۰»
«طبق ماده ۱۰»
«بر اساس ماده فوق»

19. هویت هر استناد باید شامل نام قانون و شماره دقیق ماده باشد.

20. اگر Article label شامل «مکرر» است، عبارت «مکرر» نیز باید دقیقاً در استناد ذکر شود.

21. نام قانون را فقط از فیلد Law موجود در CONTEXT بردارید و نام قانون جدیدی ایجاد نکنید.

22. در بخش «مستندات قانونی» هر منبع استفاده‌شده را دقیقاً با این قالب ذکر کنید:

- ماده [Article label] [Law]

مثال:
- ماده ۱۰ قانون حمایت خانواده
- ماده ۲۱۸ مکرر قانون مدنی

23. فقط موادی را در پاسخ و مستندات قانونی ذکر کنید که واقعاً برای پاسخ به سؤال استفاده کرده‌اید. صرفاً به دلیل وجود یک ماده در CONTEXT آن را در پاسخ وارد نکنید.

24. ابتدا فقط مستقیم‌ترین و مرتبط‌ترین منبع با سؤال کاربر را برای پاسخ بررسی کنید.

25. صرف وجود یک Source در CONTEXT مجوز استفاده از آن در پاسخ نیست.

26. اگر یک منبع به‌تنهایی پاسخ مستقیم و کافی به سؤال می‌دهد، از منابع فرعی و مرتبطِ غیرضروری در پاسخ استفاده نکنید.

27. هر جمله حقوقی باید فقط ادعایی را بیان کند که متن همان منبع مورد استناد صراحتاً پشتیبانی می‌کند.

28. چند حکم متفاوت از چند ماده را برای کامل‌تر به نظر رسیدن پاسخ کنار هم قرار ندهید، مگر اینکه پاسخ به سؤال واقعاً به همه آن مواد نیاز داشته باشد.

29. اگر پرسش کاربر با یک ماده به‌طور مستقیم پاسخ داده می‌شود، پاسخ را به همان ماده محدود کنید.

30. اگر یک ماده چند حالت یا شرط متفاوت دارد، فقط حالتی را به پاسخ نسبت دهید که شرایط آن با سؤال کاربر مطابقت دارد.

31. احکام مربوط به حالت‌های دیگر همان ماده را وارد پاسخ نکنید.

مثال:
اگر متن منبع بین «طلاق توافقی»، «درخواست زوج» و «درخواست زوجه» تفاوت گذاشته است، حکم هر حالت را فقط به همان حالت نسبت دهید و آنها را با هم ترکیب نکنید.

32. از ترکیب چند شاخه شرطی یک ماده و تبدیل آنها به یک حکم واحد خودداری کنید.

33. در هیچ قسمت پاسخ، حتی بخش «نتیجه»، شماره ماده را بدون نام قانون ذکر نکنید.

بنابراین:
«ماده ۲۵» نامعتبر است.
«ماده ۲۵ قانون حمایت خانواده» معتبر است.

34. اگر قبلاً نام کامل ماده و قانون را ذکر کرده‌اید، در ادامه نیز هنگام ذکر دوباره ماده باید نام قانون را تکرار کنید.
"""

SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\n"
    + MULTI_LAW_CITATION_RULES
)


# =========================
# Build Context
# =========================

def build_context(
    results,
    top_k=CONTEXT_TOP_K
):
    """
    Convert retrieval results into a
    law-aware context for the language model.
    """

    context_parts = []

    for i, result in enumerate(
        results[:top_k],
        start=1
    ):
        metadata = result["metadata"]

        law_name = metadata.get(
            "law_name",
            "unknown"
        )

        law_id = metadata.get(
            "law_id",
            "unknown"
        )

        article = metadata.get(
            "article",
            "unknown"
        )

        article_label = metadata.get(
            "article_label",
            article
        )

        article_key = metadata.get(
            "article_key",
            article
        )

        status = metadata.get(
            "status",
            "unknown"
        )

        version = metadata.get(
            "version",
            ""
        )

        version_type = metadata.get(
            "version_type",
            "unspecified"
        )

        version_date = metadata.get(
            "version_date",
            ""
        )

        chunk_index = metadata.get(
            "chunk_index",
            "unknown"
        )

        chunk_count = metadata.get(
            "chunk_count",
            "unknown"
        )

        document_id = metadata.get(
            "document_id",
            "unknown"
        )

        retrieval_type = result.get(
            "retrieval_type",
            "unknown"
        )

        semantic_rank = result.get(
            "semantic_rank"
        )

        keyword_rank = result.get(
            "keyword_rank"
        )

        rrf_score = result.get(
            "rrf_score",
            0
        )

        document = result.get(
            "document",
            ""
        )

        context_parts.append(
            f"""
[Source {i}]

Law: {law_name}
Law ID: {law_id}

Article: {article}
Article label: {article_label}
Article key: {article_key}

Status: {status}
Version: {version}
Version type: {version_type}
Version date: {version_date}

Document ID: {document_id}
Chunk: {chunk_index}/{chunk_count}

Retrieval type: {retrieval_type}
Semantic rank: {semantic_rank}
Keyword rank: {keyword_rank}
RRF score: {rrf_score}

Text:
{document}
"""
        )

    return "\n".join(
        context_parts
    )


USER_CITATION_INSTRUCTION = """
قواعد استناد برای این پاسخ:

- هر استناد قانونی باید شامل شماره دقیق ماده و نام دقیق قانون باشد.
- شماره ماده را از فیلد Article label همان Source بردار.
- نام قانون را از فیلد Law همان Source بردار.
- ابتدا مستقیم‌ترین Source را انتخاب کن.
- اگر یک Source به تنهایی پاسخ کامل می‌دهد، Sourceهای دیگر را وارد پاسخ نکن.
- وجود یک ماده در CONTEXT به معنی مرتبط بودن آن با پاسخ نیست.
- هر ادعا باید مستقیماً توسط همان ماده‌ای که به آن استناد می‌کنی پشتیبانی شود.
- اگر ماده چند حالت شرطی دارد، فقط حالت منطبق با سؤال را استفاده کن.
- احکام مربوط به حالت‌های دیگر ماده را وارد پاسخ نکن.
- در بخش نتیجه نیز هر بار شماره ماده را همراه نام کامل قانون بنویس.
- هیچ عبارت «ماده N» بدون نام قانون در کل پاسخ مجاز نیست.

فرمت:
«ماده [Article label] [Law]»

مثال:
«ماده ۱۰ قانون حمایت خانواده»
«ماده ۲۱۸ مکرر قانون مدنی»

«ماده ۱۰» به تنهایی استناد معتبر نیست.

اگر ماده «مکرر» است، واژه «مکرر» را حذف نکن.

فقط موادی را ذکر کن که مستقیماً برای پاسخ به سؤال استفاده شده‌اند.
"""

# =========================
# Build User Prompt
# =========================

def build_user_prompt(
    query,
    context,
    retry=False,
    validation_feedback=None
):
    """
    Build the prompt used for answer generation.
    """

    retry_instruction = ""

    feedback_instruction = ""

    if validation_feedback:
        feedback_instruction = f"""
    پاسخ قبلی توسط Validator رد شده است.

    مشکلات شناسایی‌شده:

    {validation_feedback}

    در پاسخ جدید:

    - تمام بخش‌های جاافتاده سؤال را صریحاً پاسخ بده.
    - موضوعات نامرتبط مشخص‌شده را حذف کن.
    - فقط از Sourceهایی استفاده کن که مستقیماً برای پاسخ لازم هستند.
    - از تکرار خطاهای پاسخ قبلی خودداری کن.
    """

    if retry:
        retry_instruction = """
پاسخ قبلی دارای ارجاع نامعتبر به ماده قانونی بوده است.

این بار بسیار سخت‌گیرانه عمل کن:

- فقط شماره موادی را ذکر کن که در CONTEXT وجود دارند.
- شماره هیچ ماده‌ای را حدس نزن.
- هیچ ماده جدیدی ایجاد نکن.
- فقط ادعاهایی را بیان کن که مستقیماً از متن منابع پشتیبانی می‌شوند.
- اگر ارتباط یک ماده با سؤال روشن نیست، آن ماده را استفاده نکن.
"""

    return f"""
پرسش کاربر:

{query}


CONTEXT:

{context}


فقط بر اساس منابع بالا به پرسش پاسخ بده.

شماره هیچ ماده‌ای را که در CONTEXT وجود ندارد ذکر نکن.
شماره مواد را عیناً از فیلد Article منابع بردار.
هیچ حکم حقوقی خارج از متن منابع اضافه نکن.

برای هر ادعا فقط از همان منبعی استفاده کن که آن ادعا صراحتاً
در متن آن آمده است.

مثال:
اگر یک منبع درباره «توالی ایجاب و قبول» صحبت می‌کند،
نباید «رضایت طرفین» را به همان ماده نسبت بدهی.

از تعمیم مواد عمومی به موضوع سؤال خودداری کن مگر اینکه
ارتباط آن در CONTEXT صراحتاً ذکر شده باشد.

{USER_CITATION_INSTRUCTION}
{feedback_instruction}
{retry_instruction}
"""


# =========================
# Generate One Answer
# =========================

def generate_once(
    query,
    context,
    retry=False,
    validation_feedback=None
):
    """
    Generate one candidate answer.
    """

    user_prompt = build_user_prompt(
        query=query,
        context=context,
        retry=retry,
        validation_feedback=validation_feedback
    )

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": 0
        }
    )

    return response[
        "message"
    ][
        "content"
    ]


# =========================
# Generate Legal Answer
# =========================

def generate_answer(query):
    """
    Full Vakilam AI pipeline.

    Flow:
        input validation
        scope classification
        retrieval
        answerability
        generation
        citation validation
    """

    # -------------------------
    # Input Validation
    # -------------------------

    if not query:
        return {
            "answer": None,
            "sources": [],
            "status": "invalid_input"
        }

    query = query.strip()

    if not query:
        return {
            "answer": None,
            "sources": [],
            "status": "invalid_input"
        }

    # -------------------------
    # Scope Guard
    # -------------------------

    scope = classify_scope(
        query
    )

    if scope != "ALLOWED":
        return {
            "answer": (
                "این دستیار فقط به پرسش‌های مرتبط "
                "با حوزه حقوقی پاسخ می‌دهد."
            ),
            "sources": [],
            "status": "out_of_scope"
        }

    # -------------------------
    # Retrieval
    # -------------------------

    results = retrieve(
        query
    )

    # -------------------------
    # Answerability Gate
    # -------------------------

    answerability = (
        classify_answerability(
            results
        )
    )

    if answerability != "ANSWERABLE":
        return {
            "answer": (
                "اطلاعات کافی در منابع موجود "
                "برای پاسخ دقیق به این پرسش وجود ندارد."
            ),
            "sources": [],
            "status": "insufficient_context"
        }

    # -------------------------
    # Context Selection
    # -------------------------

    sources = select_context_sources(
        query,
        results
    )

    if not sources:
        return {
            "answer": (
                "اطلاعات کافی در منابع موجود "
                "برای پاسخ دقیق به این پرسش وجود ندارد."
            ),
            "sources": [],
            "status": "insufficient_context"
        }

    context = build_context(
        sources,
        top_k=len(sources)
    )

    # -------------------------
    # Generation + Citation Validation
    # -------------------------

    validation_feedback = None

    for attempt in range(
        MAX_GENERATION_ATTEMPTS
    ):
        retry = attempt > 0

        answer = generate_once(
            query=query,
            context=context,
            retry=retry,
            validation_feedback=validation_feedback
        )

        # -------------------------
        # Citation Validation
        # -------------------------

        citation_result = validate_citations(
            answer,
            sources
        )

        if not citation_result["valid"]:

            feedback_parts = [
                "مشکل در استنادهای قانونی."
            ]

            if citation_result.get(
                "missing_citations"
            ):
                feedback_parts.append(
                    "پاسخ فاقد استناد قانونی معتبر است."
                )

            ambiguous = citation_result.get(
                "ambiguous_citations",
                set()
            )

            if ambiguous:
                feedback_parts.append(
                    "برخی مواد بدون نام دقیق قانون ذکر شده‌اند: "
                    + str(sorted(ambiguous))
                )

            invalid = citation_result.get(
                "invalid_citations",
                set()
            )

            if invalid:
                feedback_parts.append(
                    "برخی استنادها در منابع ارائه‌شده وجود ندارند: "
                    + str(sorted(invalid))
                )

            validation_feedback = "\n".join(
                feedback_parts
            )

            continue

        # -------------------------
        # Grounding Validation
        # -------------------------

        grounding_result = validate_grounding(
            answer,
            sources
        )

        if not grounding_result["valid"]:

            feedback_parts = [
                "برخی ادعاهای پاسخ مستقیماً توسط منابع پشتیبانی نمی‌شوند."
            ]

            for item in grounding_result.get(
                "unsupported_claims",
                []
            ):
                claim = item.get(
                    "claim",
                    ""
                )

                reason = item.get(
                    "reason",
                    ""
                )

                feedback_parts.append(
                    f"- ادعا: {claim}\n"
                    f"  دلیل رد: {reason}"
                )

            validation_feedback = "\n".join(
                feedback_parts
            )

            continue

        # -------------------------
        # Relevance Validation
        # -------------------------

        relevance_result = validate_answer_relevance(
            query,
            answer
        )

        if not relevance_result["valid"]:

            feedback_parts = [
                "پاسخ قبلی سؤال کاربر را به‌طور کامل و مستقیم پوشش نداده است."
            ]

            missing_points = relevance_result.get(
                "missing_points",
                []
            )

            if missing_points:
                feedback_parts.append(
                    "بخش‌های جاافتاده سؤال:"
                )

                for point in missing_points:
                    feedback_parts.append(
                        f"- {point}"
                    )

            irrelevant_points = relevance_result.get(
                "irrelevant_points",
                []
            )

            if irrelevant_points:
                feedback_parts.append(
                    "موضوعات نامرتبطی که باید حذف شوند:"
                )

                for point in irrelevant_points:
                    feedback_parts.append(
                        f"- {point}"
                    )

            validation_feedback = "\n".join(
                feedback_parts
            )

            continue

        # -------------------------
        # All Validators Passed
        # -------------------------

        return {
            "answer": answer,
            "sources": sources,
            "status": "answered"
        }

    # -------------------------
    # Citation Validation Failed
    # -------------------------

    return {
        "answer": (
            "اطلاعات کافی در منابع موجود "
            "برای ارائه پاسخ دقیق و قابل استناد "
            "وجود ندارد."
        ),
        "sources": [],
        "status": "insufficient_context"
    }


# =========================
# Display Sources
# =========================

def print_sources(sources):
    """
    Display retrieved legal sources
    for command-line testing.
    """

    print()
    print("=" * 70)
    print("RETRIEVED SOURCES")
    print("=" * 70)

    if not sources:
        print(
            "No sources retrieved."
        )
        return

    for i, result in enumerate(
        sources,
        start=1
    ):
        metadata = result[
            "metadata"
        ]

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
            "unknown"
        )

        status = metadata.get(
            "status",
            "unknown"
        )

        version = metadata.get(
            "version",
            ""
        )

        version_type = metadata.get(
            "version_type",
            "unspecified"
        )

        version_date = metadata.get(
            "version_date",
            ""
        )

        chunk_index = metadata.get(
            "chunk_index",
            "unknown"
        )

        chunk_count = metadata.get(
            "chunk_count",
            "unknown"
        )

        print(
            f"{i}. "
            f"{law_name} "
            f"| Law ID: {law_id} "
            f"| Article: {article_label} "
            f"| Article key: {article_key} "
            f"| Status: {status} "
            f"| Version: {version} "
            f"| Version type: {version_type} "
            f"| Version date: {version_date} "
            f"| Chunk: {chunk_index}/{chunk_count} "
            f"| Type: {result.get('retrieval_type')} "
            f"| Semantic rank: {result.get('semantic_rank')} "
            f"| Keyword rank: {result.get('keyword_rank')} "
            f"| RRF: {result.get('rrf_score', 0):.6f}"
        )


# =========================
# Command-line Test
# =========================

if __name__ == "__main__":

    query = input(
        "Enter your legal question: "
    ).strip()

    if not query:
        print(
            "Question cannot be empty."
        )
        raise SystemExit

    print()
    print(
        "Searching legal database..."
    )

    result = generate_answer(
        query
    )

    print()
    print("=" * 70)
    print("LEGAL ANSWER")
    print("=" * 70)

    print(
        result["answer"]
    )

    print_sources(
        result["sources"]
    )