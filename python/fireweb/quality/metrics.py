"""Coherence, degeneration, script-contamination, and deterministic grading metrics."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prompts import EvalPrompt

# Unicode ranges for script detection
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF\u3040-\u30FF\uAC00-\uD7AF]")
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Strip <think>...</think> reasoning blocks if a model emits them (e.g. Qwen3)."""
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    # Handle unclosed <think> if model ran out of tokens inside thinking
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        before = cleaned[:idx].strip()
        return before if before else cleaned
    return cleaned


def script_stats(text: str) -> dict[str, float]:
    """Compute character script ratios over alphabetic characters."""
    alpha = [ch for ch in text if ch.isalpha()]
    total = len(alpha)
    if total == 0:
        return {"cyrillic": 0.0, "latin": 0.0, "cjk": 0.0, "cjk_count": 0, "replacement_chars": text.count("\ufffd")}
    cyr = len(_CYRILLIC_RE.findall(text))
    lat = len(_LATIN_RE.findall(text))
    cjk = len(_CJK_RE.findall(text))
    return {
        "cyrillic": cyr / total,
        "latin": lat / total,
        "cjk": cjk / total,
        "cjk_count": cjk,
        "replacement_chars": text.count("\ufffd"),
    }


def ngram_repetition_ratio(text: str, n: int = 4) -> float:
    """Return fraction of repeated n-grams (0.0 = no repetition, 1.0 = pure loop)."""
    tokens = re.findall(r"\w+|[^\w\s]", text.lower())
    if len(tokens) < n + 1:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(ngrams)


def detect_degeneration(text: str, language: str) -> list[str]:
    """Detect common LLM degeneration & contamination failures."""
    issues: list[str] = []
    if not text or not text.strip():
        issues.append("empty_output")
        return issues

    stats = script_stats(text)
    if stats["replacement_chars"] > 0:
        issues.append(f"mojibake_replacement_chars({stats['replacement_chars']})")
    if language in ("ru", "en", "mixed") and stats["cjk_count"] > 2:
        issues.append(f"cjk_leakage({stats['cjk_count']}_chars)")
    rep4 = ngram_repetition_ratio(text, n=4)
    if rep4 > 0.30:
        issues.append(f"ngram_loop(4gram_rep={rep4:.2f})")
    return issues


@dataclass
class GradeResult:
    prompt_id: str
    category: str
    language: str
    passed: bool
    score: float  # 0.0 to 1.0
    degeneration_flags: list[str] = field(default_factory=list)
    details: str = ""
    raw_output: str = ""
    cleaned_output: str = ""
    elapsed_s: float = 0.0
    tokens_generated: int = 0
    tok_per_s: float = 0.0


def _extract_python_code(text: str) -> str:
    """Extract Python code from markdown fences or raw output."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def _grade_python_code(cleaned: str, expected: dict[str, Any]) -> tuple[bool, float, str]:
    code = _extract_python_code(cleaned)
    fn_name = expected["fn_name"]
    tests = expected["tests"]

    harness_lines = [
        code,
        "",
        f"assert callable({fn_name}), 'Function {fn_name} not defined'",
        "passed = 0",
        f"total = {len(tests)}",
    ]
    for idx, (call_expr, expected_val) in enumerate(tests):
        harness_lines.append(
            f"res_{idx} = {call_expr}\n"
            f"if res_{idx} == {repr(expected_val)}:\n"
            f"    passed += 1\n"
            f"else:\n"
            f"    print(f'FAIL #{idx}: got {{res_{idx}!r}}, expected {repr(expected_val)}')"
        )
    harness_lines.append("print(f'SCORE:{passed}/{total}')")
    script = "\n".join(harness_lines)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tf_path = tf.name

    try:
        proc = subprocess.run(
            [sys.executable, tf_path],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        m = re.search(r"SCORE:(\d+)/(\d+)", out)
        if m:
            p, t = int(m.group(1)), int(m.group(2))
            score = p / t if t > 0 else 0.0
            return (p == t), score, out.replace("\n", " | ")[:240]
        return False, 0.0, f"runtime_error: {out[:220]}"
    except subprocess.TimeoutExpired:
        return False, 0.0, "timeout_exceeded"
    except Exception as exc:
        return False, 0.0, f"exec_error: {exc}"
    finally:
        Path(tf_path).unlink(missing_ok=True)


def _grade_numeric(cleaned: str, expected: dict[str, Any]) -> tuple[bool, float, str]:
    target = float(expected["value"])
    tol = float(expected.get("tol", 1e-3))

    # Prefer explicit Answer: / Ответ: line
    m = re.search(r"(?:answer|ответ)\s*[:=]\s*([-+]?\d+(?:[.,]\d+)?)", cleaned, re.IGNORECASE)
    if m:
        val = float(m.group(1).replace(",", "."))
        ok = abs(val - target) <= tol
        return ok, (1.0 if ok else 0.0), f"extracted={val}, expected={target}"

    # Fallback: last number in response
    nums = re.findall(r"[-+]?\d+(?:[.,]\d+)?", cleaned)
    if nums:
        val = float(nums[-1].replace(",", "."))
        ok = abs(val - target) <= tol
        return ok, (0.85 if ok else 0.0), f"fallback_last_num={val}, expected={target}"
    return False, 0.0, "no_number_found"


def _grade_json_schema(cleaned: str, expected: dict[str, Any]) -> tuple[bool, float, str]:
    raw = cleaned.strip()
    if expected.get("strict_no_markdown") and "```" in raw:
        # Still try parsing inside fence for partial credit
        inner = _extract_python_code(raw)
        try:
            obj = json.loads(inner)
            if obj == expected["exact_kv"]:
                return False, 0.5, "valid_json_but_wrapped_in_markdown"
        except Exception:
            pass
        return False, 0.0, "markdown_fence_violation"

    try:
        obj = json.loads(raw)
    except Exception as exc:
        return False, 0.0, f"invalid_json: {exc}"

    exact_kv = expected.get("exact_kv", {})
    if obj == exact_kv:
        return True, 1.0, "exact_json_match"
    matched = sum(1 for k, v in exact_kv.items() if obj.get(k) == v and type(obj.get(k)) is type(v))
    return False, matched / max(len(exact_kv), 1), f"partial_json: {obj}"


def _grade_exact(cleaned: str, expected: dict[str, Any]) -> tuple[bool, float, str]:
    norm = re.sub(r"[.\s!?,:;\"'`]+$", "", cleaned.strip().lower())
    accepted = [a.lower() for a in expected["accepted"]]
    if norm in accepted:
        return True, 1.0, f"exact_match({norm})"
    for a in accepted:
        if a in norm and len(norm) <= len(a) + 20:
            return False, 0.5, f"contains_answer_with_extra_text({norm[:60]})"
    return False, 0.0, f"mismatch({norm[:80]})"


def _grade_keywords(cleaned: str, expected: dict[str, Any]) -> tuple[bool, float, str]:
    low = cleaned.lower()
    checks = 0
    passed_checks = 0
    notes: list[str] = []

    if "require_cyrillic_ratio" in expected:
        checks += 1
        cyr = script_stats(cleaned)["cyrillic"]
        if cyr >= expected["require_cyrillic_ratio"]:
            passed_checks += 1
        else:
            notes.append(f"low_cyr({cyr:.2f})")

    for kw in expected.get("must_contain_all", []):
        checks += 1
        if kw.lower() in low:
            passed_checks += 1
        else:
            notes.append(f"missing({kw})")

    for group in expected.get("must_contain_any", []):
        checks += 1
        if any(alt.lower() in low for alt in group):
            passed_checks += 1
        else:
            notes.append(f"missing_any({group[0]})")

    for forbidden in expected.get("must_not_contain", []):
        checks += 1
        if forbidden.lower() not in low:
            passed_checks += 1
        else:
            notes.append(f"forbidden({forbidden})")

    if "min_chars" in expected:
        checks += 1
        if len(cleaned) >= expected["min_chars"]:
            passed_checks += 1
        else:
            notes.append(f"too_short({len(cleaned)})")

    if "max_chars" in expected:
        checks += 1
        if len(cleaned) <= expected["max_chars"]:
            passed_checks += 1
        else:
            notes.append(f"too_long({len(cleaned)})")

    if "max_ngram_rep" in expected:
        checks += 1
        rep = ngram_repetition_ratio(cleaned, n=3)
        if rep <= expected["max_ngram_rep"]:
            passed_checks += 1
        else:
            notes.append(f"high_rep({rep:.2f})")

    score = passed_checks / max(checks, 1)
    return (passed_checks == checks), score, (", ".join(notes) if notes else "all_checks_passed")


def _grade_constraints(cleaned: str, expected: dict[str, Any]) -> tuple[bool, float, str]:
    low = cleaned.lower()
    checks = 0
    passed_checks = 0
    notes: list[str] = []

    if "require_cyrillic_ratio" in expected:
        checks += 1
        cyr = script_stats(cleaned)["cyrillic"]
        if cyr >= expected["require_cyrillic_ratio"]:
            passed_checks += 1
        else:
            notes.append(f"low_cyr({cyr:.2f})")

    if expected.get("forbid_cjk"):
        checks += 1
        cjk = script_stats(cleaned)["cjk_count"]
        if cjk == 0:
            passed_checks += 1
        else:
            notes.append(f"cjk_found({cjk})")

    if "forbidden_chars" in expected:
        checks += 1
        bad = [ch for ch in expected["forbidden_chars"] if ch in cleaned]
        if not bad:
            passed_checks += 1
        else:
            notes.append(f"forbidden_char({bad})")

    if "numbered_items" in expected:
        checks += 1
        items = re.findall(r"(?m)^\s*\d+[.)]\s+\S+", cleaned)
        if len(items) == expected["numbered_items"]:
            passed_checks += 1
        else:
            notes.append(f"numbered_items={len(items)}!=3")

    if "forbid_prefixes" in expected:
        checks += 1
        first_word = re.split(r"\W+", low.strip())[0] if low.strip() else ""
        if first_word not in expected["forbid_prefixes"]:
            passed_checks += 1
        else:
            notes.append(f"chatty_prefix({first_word})")

    if "min_chars" in expected:
        checks += 1
        if len(cleaned) >= expected["min_chars"]:
            passed_checks += 1
        else:
            notes.append(f"too_short({len(cleaned)})")

    if "max_chars" in expected:
        checks += 1
        if len(cleaned) <= expected["max_chars"]:
            passed_checks += 1
        else:
            notes.append(f"too_long({len(cleaned)})")

    if "max_sentences" in expected or "min_sentences" in expected:
        checks += 1
        sents = [s for s in re.split(r"[.!?]+", cleaned) if s.strip()]
        ok = True
        if "min_sentences" in expected and len(sents) < expected["min_sentences"]:
            ok = False
        if "max_sentences" in expected and len(sents) > expected["max_sentences"]:
            ok = False
        if ok:
            passed_checks += 1
        else:
            notes.append(f"sentences={len(sents)}")

    if "keywords_any" in expected:
        checks += 1
        if any(k.lower() in low for k in expected["keywords_any"]):
            passed_checks += 1
        else:
            notes.append("missing_domain_keywords")

    score = passed_checks / max(checks, 1)
    return (passed_checks == checks), score, (", ".join(notes) if notes else "all_constraints_met")


def grade_response(
    prompt: EvalPrompt,
    raw_output: str,
    elapsed_s: float = 0.0,
    tokens_generated: int = 0,
    tok_per_s: float = 0.0,
) -> GradeResult:
    """Grade a single model response with degeneration penalty."""
    cleaned = strip_thinking(raw_output)
    degen = detect_degeneration(cleaned, prompt.language)

    if "empty_output" in degen:
        return GradeResult(
            prompt_id=prompt.id,
            category=prompt.category,
            language=prompt.language,
            passed=False,
            score=0.0,
            degeneration_flags=degen,
            details="empty_output",
            raw_output=raw_output,
            cleaned_output=cleaned,
            elapsed_s=elapsed_s,
            tokens_generated=tokens_generated,
            tok_per_s=tok_per_s,
        )

    graders = {
        "python_code": _grade_python_code,
        "numeric": _grade_numeric,
        "json_schema": _grade_json_schema,
        "exact": _grade_exact,
        "keywords": _grade_keywords,
        "constraints": _grade_constraints,
    }
    grader_fn = graders[prompt.grader]
    passed, score, details = grader_fn(cleaned, prompt.expected)

    # Penalize degeneration (CJK leakage, mojibake, n-gram loops)
    if degen:
        passed = False
        score = max(0.0, score * 0.5)
        details = f"{details}; degen={degen}"

    return GradeResult(
        prompt_id=prompt.id,
        category=prompt.category,
        language=prompt.language,
        passed=passed,
        score=round(score, 4),
        degeneration_flags=degen,
        details=details,
        raw_output=raw_output,
        cleaned_output=cleaned,
        elapsed_s=round(elapsed_s, 3),
        tokens_generated=tokens_generated,
        tok_per_s=round(tok_per_s, 2),
    )


def summarize_results(results: list[GradeResult]) -> dict[str, Any]:
    """Compute overall quality score (0-100), per-category scores, and usability verdict."""
    if not results:
        return {"overall_score": 0.0, "verdict": "NO_DATA"}

    by_cat: dict[str, list[GradeResult]] = {}
    for r in results:
        by_cat.setdefault(r.category, []).append(r)

    cat_summary = {}
    for cat, items in by_cat.items():
        avg = sum(i.score for i in items) / len(items) * 100.0
        pass_rate = sum(1 for i in items if i.passed) / len(items) * 100.0
        cat_summary[cat] = {
            "score": round(avg, 1),
            "pass_rate": round(pass_rate, 1),
            "passed": sum(1 for i in items if i.passed),
            "total": len(items),
        }

    overall = sum(r.score for r in results) / len(results) * 100.0
    pass_rate = sum(1 for r in results if r.passed) / len(results) * 100.0
    degen_count = sum(1 for r in results if r.degeneration_flags)
    degen_rate = degen_count / len(results) * 100.0
    avg_tps = sum(r.tok_per_s for r in results if r.tok_per_s > 0) / max(
        sum(1 for r in results if r.tok_per_s > 0), 1
    )

    if overall < 50.0 or degen_rate > 25.0:
        verdict = "UNUSABLE (ПОЛНЕЙШЕЕ ДЕРЬМО - switch to Qwen3-4B)"
    elif overall < 72.0 or degen_rate > 10.0:
        verdict = "MARGINAL (weak coherence/accuracy - prefer Qwen3-4B)"
    else:
        verdict = "USABLE (high coherence & instruction adherence)"

    return {
        "overall_score": round(overall, 1),
        "pass_rate": round(pass_rate, 1),
        "passed": sum(1 for r in results if r.passed),
        "total": len(results),
        "degeneration_count": degen_count,
        "degeneration_rate": round(degen_rate, 1),
        "avg_tok_per_s": round(avg_tps, 2),
        "categories": cat_summary,
        "verdict": verdict,
    }
