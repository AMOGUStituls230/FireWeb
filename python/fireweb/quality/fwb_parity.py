"""GGUF vs FireWeb (.fwb) inference parity & quantization-degradation verifier."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from backends import InferenceBackend
from metrics import GradeResult, grade_response, strip_thinking, summarize_results
from prompts import EVAL_PROMPTS, EvalPrompt


def token_jaccard(a: str, b: str) -> float:
    """Normalized token-set Jaccard similarity between two outputs."""
    ta = set(re.findall(r"\w+|[^\w\s]", a.lower()))
    tb = set(re.findall(r"\w+|[^\w\s]", b.lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def logprob_kl_divergence(
    ref_lps: list[dict[str, float]],
    cand_lps: list[dict[str, float]],
) -> float | None:
    """Compute mean symmetric KL divergence across aligned top-k logprob distributions."""
    n = min(len(ref_lps), len(cand_lps))
    if n == 0:
        return None
    total_kl = 0.0
    for i in range(n):
        p_raw = {k: math.exp(v) for k, v in ref_lps[i].items()}
        q_raw = {k: math.exp(v) for k, v in cand_lps[i].items()}
        keys = set(p_raw) | set(q_raw)
        eps = 1e-7
        p_sum = sum(p_raw.get(k, eps) for k in keys)
        q_sum = sum(q_raw.get(k, eps) for k in keys)
        kl = 0.0
        for k in keys:
            pk = p_raw.get(k, eps) / p_sum
            qk = q_raw.get(k, eps) / q_sum
            kl += 0.5 * (pk * math.log(pk / qk) + qk * math.log(qk / pk))
        total_kl += kl
    return round(total_kl / n, 5)


@dataclass
class ParityItem:
    prompt_id: str
    exact_match: bool
    token_similarity: float
    kl_divergence: float | None
    ref_score: float
    cand_score: float
    score_delta: float


@dataclass
class ParityReport:
    ref_name: str
    cand_name: str
    passed: bool
    exact_match_rate: float
    mean_token_similarity: float
    mean_kl_divergence: float | None
    ref_overall_score: float
    cand_overall_score: float
    overall_score_delta: float
    items: list[ParityItem] = field(default_factory=list)
    failure_reasons: list[str] = field(default_factory=list)


def verify_fwb_parity(
    ref_backend: InferenceBackend,
    fwb_backend: InferenceBackend,
    prompts: list[EvalPrompt] | None = None,
    max_score_drop: float = 3.0,
    min_mean_similarity: float = 0.85,
    max_mean_kl: float = 0.15,
) -> ParityReport:
    """Run identical greedy prompts on Reference GGUF and FireWeb .fwb to verify zero degradation."""
    prompts = prompts or EVAL_PROMPTS
    ref_grades: list[GradeResult] = []
    cand_grades: list[GradeResult] = []
    items: list[ParityItem] = []

    for p in prompts:
        r_res = ref_backend.generate(p, collect_logprobs=True)
        c_res = fwb_backend.generate(p, collect_logprobs=True)

        r_grade = grade_response(p, r_res.text, r_res.elapsed_s, r_res.tokens_generated, r_res.tok_per_s)
        c_grade = grade_response(p, c_res.text, c_res.elapsed_s, c_res.tokens_generated, c_res.tok_per_s)
        ref_grades.append(r_grade)
        cand_grades.append(c_grade)

        r_clean = strip_thinking(r_res.text).strip()
        c_clean = strip_thinking(c_res.text).strip()
        exact = r_clean == c_clean
        sim = token_jaccard(r_clean, c_clean)
        kl = logprob_kl_divergence(r_res.top_logprobs, c_res.top_logprobs)

        items.append(
            ParityItem(
                prompt_id=p.id,
                exact_match=exact,
                token_similarity=round(sim, 4),
                kl_divergence=kl,
                ref_score=r_grade.score,
                cand_score=c_grade.score,
                score_delta=round(c_grade.score - r_grade.score, 4),
            )
        )

    ref_sum = summarize_results(ref_grades)
    cand_sum = summarize_results(cand_grades)

    exact_rate = sum(1 for i in items if i.exact_match) / max(len(items), 1)
    mean_sim = sum(i.token_similarity for i in items) / max(len(items), 1)
    kl_vals = [i.kl_divergence for i in items if i.kl_divergence is not None]
    mean_kl = round(sum(kl_vals) / len(kl_vals), 5) if kl_vals else None
    delta = round(cand_sum["overall_score"] - ref_sum["overall_score"], 2)

    reasons: list[str] = []
    if delta < -max_score_drop:
        reasons.append(f"Quality score dropped by {-delta:.1f} pts (limit: {max_score_drop})")
    if mean_sim < min_mean_similarity:
        reasons.append(f"Mean token similarity {mean_sim:.3f} < {min_mean_similarity}")
    if mean_kl is not None and mean_kl > max_mean_kl:
        reasons.append(f"Mean logprob KL divergence {mean_kl:.4f} > {max_mean_kl}")

    return ParityReport(
        ref_name=ref_backend.name,
        cand_name=fwb_backend.name,
        passed=(len(reasons) == 0),
        exact_match_rate=round(exact_rate, 4),
        mean_token_similarity=round(mean_sim, 4),
        mean_kl_divergence=mean_kl,
        ref_overall_score=ref_sum["overall_score"],
        cand_overall_score=cand_sum["overall_score"],
        overall_score_delta=delta,
        items=items,
        failure_reasons=reasons,
    )
