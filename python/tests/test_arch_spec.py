"""Unit tests for FireWeb Track 1 (arch-spec)."""

import random
import unittest

if __package__:
    from .kv_cache import (
        KVQuantPrecision,
        PagedQuantizedKVCache,
        cosine_similarity,
        dequantize_q4_0,
        dequantize_q8_0,
        quantize_q4_0,
        quantize_q8_0,
    )
    from .memory_planner import (
        HardwareSpec,
        MemoryPoolPlanner,
        ModelSpec27B,
        plan_activation_arena,
        verify_arena_no_overlaps,
    )
    from .speculative import (
        SpeculativeConfig,
        SpeculativeDecoder,
        build_tree_attention_mask,
        estimate_27b_throughput,
    )
else:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "fireweb" / "spec"))
    from kv_cache import (
        KVQuantPrecision,
        PagedQuantizedKVCache,
        cosine_similarity,
        dequantize_q4_0,
        dequantize_q8_0,
        quantize_q4_0,
        quantize_q8_0,
    )
    from memory_planner import (
        HardwareSpec,
        MemoryPoolPlanner,
        ModelSpec27B,
        plan_activation_arena,
        verify_arena_no_overlaps,
    )
    from speculative import (
        SpeculativeConfig,
        SpeculativeDecoder,
        build_tree_attention_mask,
        estimate_27b_throughput,
    )


class TestPagedQuantizedKVCache(unittest.TestCase):
    def test_q8_and_q4_quant_roundtrip_fidelity(self) -> None:
        rng = random.Random(99)
        vec = [rng.gauss(0.0, 0.5) for _ in range(256)]

        q8, s8 = quantize_q8_0(vec)
        rec8 = dequantize_q8_0(q8, s8)
        self.assertGreater(cosine_similarity(vec, rec8), 0.999)

        q4, s4 = quantize_q4_0(vec)
        rec4 = dequantize_q4_0(q4, s4, len(vec))
        self.assertGreater(cosine_similarity(vec, rec4), 0.985)

    def test_mixed_precision_tiering_and_rollback(self) -> None:
        kv = PagedQuantizedKVCache(
            num_layers=2,
            num_kv_heads=2,
            head_dim=32,
            block_size=16,
            sink_tokens=4,
            window_tokens=32,
        )
        kv.create_sequence(0)
        for i in range(80):
            vec = [float((i % 7) - 3) * 0.1] * 64
            kv.append_token_all_layers(0, k_vec=vec, v_vec=vec)

        self.assertEqual(kv.seq_len(0), 80)
        # Sink block (idx 0) and tail window blocks should be Q8_0; middle block (idx 1) Q4_0
        layer0_blocks = kv._page_tables[0][0]
        self.assertEqual(layer0_blocks[0].precision, KVQuantPrecision.Q8_0)
        self.assertEqual(layer0_blocks[1].precision, KVQuantPrecision.Q4_0)
        self.assertEqual(layer0_blocks[-1].precision, KVQuantPrecision.Q8_0)

        # Verify savings vs FP16
        self.assertLess(kv.vram_bytes(0), kv.fp16_baseline_bytes(80) * 0.5)

        # Speculative rollback
        rolled = kv.rollback(0, 74)
        self.assertEqual(rolled, 6)
        self.assertEqual(kv.seq_len(0), 74)

    def test_cow_fork_isolation(self) -> None:
        kv = PagedQuantizedKVCache(num_layers=1, num_kv_heads=1, head_dim=32, block_size=16)
        kv.create_sequence(1)
        for _ in range(10):
            kv.append_token_all_layers(1, k_vec=[0.2] * 32, v_vec=[0.3] * 32)
        kv.fork_sequence(1, 2)
        kv.append_token_all_layers(2, k_vec=[0.9] * 32, v_vec=[0.9] * 32)
        self.assertEqual(kv.seq_len(1), 10)
        self.assertEqual(kv.seq_len(2), 11)
        k1, _ = kv.read_kv(1, 0, 9)
        self.assertAlmostEqual(k1[0], 0.2, places=1)


class TestSpeculativeDecoder(unittest.TestCase):
    def test_rejection_sampling_and_kv_sync(self) -> None:
        kv = PagedQuantizedKVCache(num_layers=2, num_kv_heads=2, head_dim=32, block_size=8)
        kv.create_sequence(0)
        dec = SpeculativeDecoder(kv, SpeculativeConfig(initial_gamma=4, seed=42))

        draft_tokens = [1, 2, 1, 2]
        draft_probs = [[0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]
        target_probs = [
            [0.1, 0.85, 0.05],
            [0.1, 0.1, 0.8],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.2, 0.5, 0.3],
        ]
        res = dec.verify_step(0, draft_tokens, draft_probs, target_probs)
        self.assertGreaterEqual(len(res.accepted_tokens), 1)
        self.assertLessEqual(len(res.accepted_tokens), 5)
        self.assertEqual(kv.seq_len(0), len(res.accepted_tokens))

    def test_tree_attention_mask(self) -> None:
        # Root 0 -> children 1, 2; 1 -> child 3
        mask = build_tree_attention_mask([-1, 0, 0, 1])
        self.assertEqual(mask[3], [1, 1, 0, 1])
        self.assertEqual(mask[2], [1, 0, 1, 0])

    def test_throughput_target_50_plus_tok_s(self) -> None:
        planner = MemoryPoolPlanner(HardwareSpec())
        moe = ModelSpec27B(
            name="MoE-27B", params_billions=27.2, weight_bits=4.6,
            is_moe=True, active_params_billions=5.5,
        )
        plan = planner.plan_27b(moe, context_len=8192)
        est = estimate_27b_throughput(
            vram_resident_fraction=plan.vram_resident_fraction,
            model_size_gb=plan.total_weight_mb / 1024.0,
            active_size_gb=(5.5 / 27.2) * (plan.total_weight_mb / 1024.0),
            gamma=6,
            alpha=0.80,
        )
        self.assertGreaterEqual(est.fireweb_tok_per_sec, 50.0)


class TestMemoryPoolPlanner(unittest.TestCase):
    def test_arena_no_overlaps_and_checkpoint_savings(self) -> None:
        model = ModelSpec27B()
        act = plan_activation_arena(model, batch_tokens=512, ffn_chunk_tokens=128)
        self.assertTrue(verify_arena_no_overlaps(act.assignments))
        self.assertGreater(act.reduction_pct, 60.0)

    def test_27b_q4_fits_8gb_vram_16gb_ram(self) -> None:
        planner = MemoryPoolPlanner(HardwareSpec())
        model = ModelSpec27B(name="Dense-27B-Q4_K_M", params_billions=27.2, weight_bits=4.6)
        plan = planner.plan_27b(model, context_len=8192)
        self.assertTrue(plan.fits_target_hardware)
        self.assertEqual(plan.nvme_spill_mb, 0.0)
        self.assertLessEqual(plan.vram_used_total_mb, planner.hw.usable_vram_mb)
        self.assertLessEqual(plan.ram_weights_mb, planner.hw.usable_ram_mb)


if __name__ == "__main__":
    unittest.main()
