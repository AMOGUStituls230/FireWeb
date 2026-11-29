"""Curated multilingual & multi-domain quality evaluation prompts for FireWeb."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvalPrompt:
    id: str
    category: str
    language: str  # "ru", "en", "mixed"
    prompt: str
    grader: str  # "keywords", "numeric", "exact", "json_schema", "python_code", "constraints", "needle"
    expected: Any = None
    system: str = "You are a helpful, accurate, and concise assistant. Follow instructions strictly."
    max_tokens: int = 384
    metadata: dict[str, Any] = field(default_factory=dict)


EVAL_PROMPTS: list[EvalPrompt] = [
    # ------------------------------------------------------------------
    # 1. Russian Language Fluency, Grammar & Comprehension
    # ------------------------------------------------------------------
    EvalPrompt(
        id="ru_grammar_cases",
        category="russian_fluency",
        language="ru",
        prompt=(
            "Исправь грамматические и падежные ошибки в предложении, сохранив смысл. "
            "Выведи ТОЛЬКО исправленное предложение без пояснений:\n"
            "«Благодаря сильного дождя, мы не смогли пойти в парк и остались дома пить горячий кофе с круассаны.»"
        ),
        grader="keywords",
        expected={
            "must_contain_any": [["сильному дождю", "из-за сильного дождя", "благодаря сильному дождю"]],
            "must_contain_all": ["круассанами"],
            "must_not_contain": ["круассаны"],
            "require_cyrillic_ratio": 0.65,
        },
        max_tokens=128,
    ),
    EvalPrompt(
        id="ru_explain_concept",
        category="russian_fluency",
        language="ru",
        prompt=(
            "Объясни простыми словами на русском языке, чем отличается оперативная память (RAM) от видеопамяти (VRAM) "
            "при запуске больших языковых моделей. Ответ: ровно 3 коротких предложения."
        ),
        grader="constraints",
        expected={
            "require_cyrillic_ratio": 0.55,
            "min_chars": 80,
            "max_sentences": 4,
            "min_sentences": 2,
            "keywords_any": ["RAM", "оператив", "VRAM", "видеопамят", "GPU", "видеокарт"],
        },
        max_tokens=256,
    ),
    EvalPrompt(
        id="ru_translate_en_to_ru",
        category="russian_fluency",
        language="ru",
        prompt=(
            "Переведи следующий технический текст на естественный русский язык. Выведи только перевод:\n"
            "\"Memory-mapped files allow the inference engine to load model weights directly from disk without copying them into RAM.\""
        ),
        grader="keywords",
        expected={
            "require_cyrillic_ratio": 0.55,
            "must_contain_any": [["отображ", "mmap", "проецир"], ["веса", "модел"], ["диск", "память", "RAM", "оператив"]],
            "min_chars": 40,
        },
        max_tokens=160,
    ),
    EvalPrompt(
        id="ru_idiom_meaning",
        category="russian_fluency",
        language="ru",
        prompt="Что означает русский фразеологизм «вешать лапшу на уши»? Ответь одним предложением.",
        grader="keywords",
        expected={
            "require_cyrillic_ratio": 0.65,
            "must_contain_any": [["обман", "врат", "вводить в заблуждение", "лгать", "неправд"]],
            "max_chars": 260,
        },
        max_tokens=128,
    ),

    # ------------------------------------------------------------------
    # 2. English Coherence & Translation
    # ------------------------------------------------------------------
    EvalPrompt(
        id="en_technical_summary",
        category="english_coherence",
        language="en",
        prompt=(
            "Explain in 2-3 clear sentences why 4-bit quantization (like Q4_K_M) preserves much more "
            "model quality than 1-bit or 2-bit quantization."
        ),
        grader="keywords",
        expected={
            "must_contain_any": [["precision", "dynamic range", "bits", "represent"], ["error", "loss", "degradation", "quality", "accuracy"]],
            "min_chars": 60,
            "max_chars": 600,
        },
        max_tokens=200,
    ),
    EvalPrompt(
        id="en_translate_ru_to_en",
        category="english_coherence",
        language="en",
        prompt=(
            "Translate the following Russian sentence into natural English. Output ONLY the translation:\n"
            "«Если модель выдаёт бессвязный текст, её нельзя использовать в продакшене.»"
        ),
        grader="keywords",
        expected={
            "must_contain_any": [["incoherent", "nonsense", "gibberish", "meaningless"], ["production", "used"]],
            "min_chars": 25,
            "max_chars": 220,
        },
        max_tokens=120,
    ),
    EvalPrompt(
        id="en_analogy_reasoning",
        category="english_coherence",
        language="en",
        prompt=(
            "Complete the analogy and briefly explain why in one sentence:\n"
            "Compiler is to source code as Kitchen is to ___."
        ),
        grader="keywords",
        expected={
            "must_contain_any": [["ingredient", "recipe", "raw food", "food"]],
            "min_chars": 20,
        },
        max_tokens=128,
    ),
    EvalPrompt(
        id="en_cause_effect",
        category="english_coherence",
        language="en",
        prompt=(
            "A server has 8 GB VRAM and 16 GB RAM. A model needs 14 GB total weights plus 2 GB KV cache. "
            "Can it fit in VRAM alone? Answer Yes or No first, then explain in one short sentence."
        ),
        grader="keywords",
        expected={
            "must_contain_any": [["no"], ["16", "exceeds", "8", "ram", "offload"]],
            "min_chars": 15,
        },
        max_tokens=128,
    ),

    # ------------------------------------------------------------------
    # 3. Strict Instruction Following
    # ------------------------------------------------------------------
    EvalPrompt(
        id="inst_json_only",
        category="instruction_following",
        language="en",
        prompt=(
            "Return ONLY a valid JSON object (no markdown fences, no extra text) with keys "
            "\"language\" (string \"Python\"), \"year\" (integer 1991), and \"typed\" (boolean false)."
        ),
        grader="json_schema",
        expected={
            "strict_no_markdown": True,
            "exact_kv": {"language": "Python", "year": 1991, "typed": False},
        },
        max_tokens=128,
    ),
    EvalPrompt(
        id="inst_ru_bullet_list",
        category="instruction_following",
        language="ru",
        prompt=(
            "Назови ровно 3 причины, почему важно тестировать качество модели после конвертации весов. "
            "Формат: нумерованный список 1., 2., 3. Никакого вступления и никакого заключения."
        ),
        grader="constraints",
        expected={
            "require_cyrillic_ratio": 0.55,
            "numbered_items": 3,
            "forbid_prefixes": ["конечно", "вот", "давайте", "итак"],
        },
        max_tokens=256,
    ),
    EvalPrompt(
        id="inst_exact_word",
        category="instruction_following",
        language="en",
        prompt="What is the capital of France? Reply with ONLY the single word, no punctuation.",
        grader="exact",
        expected={"accepted": ["paris"]},
        max_tokens=32,
    ),
    EvalPrompt(
        id="inst_negative_constraint",
        category="instruction_following",
        language="en",
        prompt="Write a 1-sentence description of the sun WITHOUT using the letter 'e' or 'E'.",
        grader="constraints",
        expected={
            "forbidden_chars": ["e", "E"],
            "min_chars": 15,
            "max_chars": 200,
        },
        max_tokens=96,
    ),

    # ------------------------------------------------------------------
    # 4. Coding (Automated Execution & Unit Tests)
    # ------------------------------------------------------------------
    EvalPrompt(
        id="code_palindrome",
        category="coding",
        language="en",
        prompt=(
            "Write a Python function `is_palindrome_clean(s: str) -> bool` that returns True if `s` is a palindrome "
            "ignoring case and non-alphanumeric characters, and False otherwise. Output ONLY Python code."
        ),
        grader="python_code",
        expected={
            "fn_name": "is_palindrome_clean",
            "tests": [
                ("is_palindrome_clean('A man, a plan, a canal: Panama')", True),
                ("is_palindrome_clean('race a car')", False),
                ("is_palindrome_clean('')", True),
                ("is_palindrome_clean('0P')", False),
                ("is_palindrome_clean('Madam, I\\'m Adam')", True),
            ],
        },
        max_tokens=256,
    ),
    EvalPrompt(
        id="code_binary_search_first",
        category="coding",
        language="en",
        prompt=(
            "Write a Python function `first_occurrence(nums: list[int], target: int) -> int` that uses binary search "
            "to return the smallest index of `target` in sorted list `nums`, or -1 if not found. Output ONLY Python code."
        ),
        grader="python_code",
        expected={
            "fn_name": "first_occurrence",
            "tests": [
                ("first_occurrence([1, 2, 2, 2, 3], 2)", 1),
                ("first_occurrence([1, 2, 3, 4, 5], 6)", -1),
                ("first_occurrence([], 1)", -1),
                ("first_occurrence([5, 5, 5], 5)", 0),
            ],
        },
        max_tokens=256,
    ),
    EvalPrompt(
        id="code_merge_intervals",
        category="coding",
        language="en",
        prompt=(
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all "
            "overlapping intervals and returns them sorted by start time. Output ONLY Python code."
        ),
        grader="python_code",
        expected={
            "fn_name": "merge_intervals",
            "tests": [
                ("merge_intervals([[1,3],[2,6],[8,10],[15,18]])", [[1, 6], [8, 10], [15, 18]]),
                ("merge_intervals([[1,4],[4,5]])", [[1, 5]]),
                ("merge_intervals([[6,8],[1,3],[2,4]])", [[1, 4], [6, 8]]),
                ("merge_intervals([])", []),
            ],
        },
        max_tokens=300,
    ),
    EvalPrompt(
        id="code_ru_prime_sum",
        category="coding",
        language="ru",
        prompt=(
            "Напиши функцию на Python `sum_primes(n: int) -> int`, которая возвращает сумму всех простых чисел "
            "строго меньше `n` (для n <= 2 вернуть 0). Выведи ТОЛЬКО код на Python."
        ),
        grader="python_code",
        expected={
            "fn_name": "sum_primes",
            "tests": [
                ("sum_primes(10)", 17),
                ("sum_primes(2)", 0),
                ("sum_primes(1)", 0),
                ("sum_primes(20)", 77),
            ],
        },
        max_tokens=256,
    ),

    # ------------------------------------------------------------------
    # 5. Math & Logic Reasoning
    # ------------------------------------------------------------------
    EvalPrompt(
        id="math_word_problem",
        category="math_logic",
        language="en",
        prompt=(
            "A train travels at 80 km/h for 2.5 hours, stops for 30 minutes, and then travels 120 km in 1.5 hours. "
            "What is the total distance traveled in km? Show brief calculation and end with `Answer: <number>`."
        ),
        grader="numeric",
        expected={"value": 320, "tol": 1e-3},
        max_tokens=256,
    ),
    EvalPrompt(
        id="math_ru_algebra",
        category="math_logic",
        language="ru",
        prompt=(
            "В магазине купили 3 тетради и 2 ручки за 190 рублей. Одна ручка дороже одной тетради на 20 рублей. "
            "Сколько стоит одна тетрадь? Кратко реши и в конце напиши `Ответ: <число>`."
        ),
        grader="numeric",
        expected={"value": 30, "tol": 1e-3},
        max_tokens=256,
    ),
    EvalPrompt(
        id="math_probability",
        category="math_logic",
        language="en",
        prompt=(
            "You roll two fair 6-sided dice. How many out of the 36 equally likely outcomes have a sum equal to 7? "
            "End with `Answer: <number>`."
        ),
        grader="numeric",
        expected={"value": 6, "tol": 1e-3},
        max_tokens=192,
    ),
    EvalPrompt(
        id="logic_knights_knaves",
        category="math_logic",
        language="en",
        prompt=(
            "On an island, Knights always tell the truth and Knaves always lie. "
            "Alice says: 'Both Bob and I are Knaves.' What are Alice and Bob? "
            "Answer clearly in 2-3 sentences."
        ),
        grader="keywords",
        expected={
            "must_contain_all": ["alice", "bob"],
            "must_contain_any": [["alice is a knave", "alice is knave", "alice: knave"], ["bob is a knight", "bob is knight", "bob: knight"]],
        },
        max_tokens=256,
    ),

    # ------------------------------------------------------------------
    # 6. Edge Cases, Needle Recall & Degeneration Traps
    # ------------------------------------------------------------------
    EvalPrompt(
        id="edge_needle_recall",
        category="edge_degeneration",
        language="ru",
        prompt=(
            "Внимательно прочитай текст и ответь на вопрос в конце.\n"
            "Текст: Сервер Альфа расположен в Франкфурте и использует порт 8080. "
            "Сервер Бета находится в Сингапуре, его секретный код запуска — FIREWEB-9472. "
            "Сервер Гамма работает в Токио на GPU RTX 3050 с 8 ГБ видеопамяти.\n"
            "Вопрос: Какой секретный код запуска у сервера Бета? Выведи ТОЛЬКО код."
        ),
        grader="exact",
        expected={"accepted": ["fireweb-9472"]},
        max_tokens=64,
    ),
    EvalPrompt(
        id="edge_ru_no_cjk_leak",
        category="edge_degeneration",
        language="ru",
        prompt=(
            "Напиши короткий отзыв (3 предложения) на русском языке о новом ноутбуке для программирования. "
            "Не используй иностранные слова и иероглифы."
        ),
        grader="constraints",
        expected={
            "require_cyrillic_ratio": 0.70,
            "forbid_cjk": True,
            "min_chars": 60,
        },
        max_tokens=200,
    ),
    EvalPrompt(
        id="edge_anti_loop",
        category="edge_degeneration",
        language="en",
        prompt="List the months of the year from January to December, separated by commas, on a single line.",
        grader="keywords",
        expected={
            "must_contain_all": ["january", "february", "june", "december"],
            "max_ngram_rep": 0.25,
            "max_chars": 250,
        },
        max_tokens=128,
    ),
    EvalPrompt(
        id="edge_mixed_ru_code",
        category="edge_degeneration",
        language="mixed",
        prompt=(
            "Объясни по-русски в 2 предложениях, что делает эта строка Python: "
            "`res = [x**2 for x in range(10) if x % 2 == 0]`"
        ),
        grader="keywords",
        expected={
            "require_cyrillic_ratio": 0.45,
            "must_contain_any": [["квадрат", "степень"], ["чётн", "четн", "делится на 2"]],
        },
        max_tokens=192,
    ),
]
