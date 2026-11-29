"""Unit tests for the FireWeb quality, coherence, degeneration, and FWB parity suite."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fireweb" / "quality"))

from backends import MockBackend
from fwb_parity import logprob_kl_divergence, token_jaccard, verify_fwb_parity
from metrics import detect_degeneration, ngram_repetition_ratio, script_stats, strip_thinking
from prompts import EVAL_PROMPTS
from run_eval import evaluate_backend


class TestQualitySuite(unittest.TestCase):
    def test_prompt_count_and_categories(self) -> None:
        self.assertGreaterEqual(len(EVAL_PROMPTS), 20)
        cats = {p.category for p in EVAL_PROMPTS}
        self.assertEqual(
            cats,
            {
                "russian_fluency",
                "english_coherence",
                "instruction_following",
                "coding",
                "math_logic",
                "edge_degeneration",
            },
        )

    def test_strip_thinking(self) -> None:
        raw = "<think>Let me calculate 2+2=4.</think>\nAnswer: 4"
        self.assertEqual(strip_thinking(raw), "Answer: 4")

    def test_degeneration_detectors(self) -> None:
        self.assertIn("empty_output", detect_degeneration("   ", "en"))
        self.assertTrue(any("cjk_leakage" in f for f in detect_degeneration("Привет мир 错误的汉字文本", "ru")))
        loop = "hello world foo bar " * 12
        self.assertGreater(ngram_repetition_ratio(loop, n=4), 0.5)
        self.assertTrue(any("ngram_loop" in f for f in detect_degeneration(loop, "en")))
        self.assertEqual(script_stats("Привет")["cyrillic"], 1.0)

    def test_perfect_mock_passes_100_percent(self) -> None:
        backend = MockBackend("perfect")
        results, summary = evaluate_backend(backend)
        self.assertEqual(summary["overall_score"], 100.0)
        self.assertEqual(summary["passed"], len(EVAL_PROMPTS))
        self.assertTrue(summary["verdict"].startswith("USABLE"))

    def test_degraded_mock_flagged_unusable(self) -> None:
        backend = MockBackend("degraded")
        results, summary = evaluate_backend(backend)
        self.assertLess(summary["overall_score"], 20.0)
        self.assertIn("UNUSABLE", summary["verdict"])

    def test_fwb_parity_pass_and_fail(self) -> None:
        ref = MockBackend("perfect")
        good_fwb = MockBackend("perfect")
        bad_fwb = MockBackend("degraded")

        ok_report = verify_fwb_parity(ref, good_fwb, prompts=EVAL_PROMPTS[:6])
        self.assertTrue(ok_report.passed)
        self.assertEqual(ok_report.exact_match_rate, 1.0)
        self.assertEqual(ok_report.overall_score_delta, 0.0)

        bad_report = verify_fwb_parity(ref, bad_fwb, prompts=EVAL_PROMPTS[:6])
        self.assertFalse(bad_report.passed)
        self.assertLess(bad_report.overall_score_delta, -50.0)
        self.assertGreater(len(bad_report.failure_reasons), 0)

    def test_kl_and_jaccard(self) -> None:
        self.assertEqual(token_jaccard("a b c", "a b c"), 1.0)
        self.assertLess(token_jaccard("a b c", "x y z"), 0.1)
        kl = logprob_kl_divergence([{"a": -0.1, "b": -2.3}], [{"a": -0.1, "b": -2.3}])
        self.assertEqual(kl, 0.0)


if __name__ == "__main__":
    unittest.main()
