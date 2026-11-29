"""Comprehensive tests for FireWeb CLI, telemetry, GGUF/FWB format, offload planner, and chat."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from fireweb_cli.chat import ChatSessionState, handle_slash_command
from fireweb_cli.cli import app
from fireweb_cli.model_format import convert_gguf_to_fwb, inspect_fwb, inspect_gguf, inspect_model
from fireweb_cli.offload import Residency, plan_offload
from fireweb_cli.telemetry import HardwareSnapshot, TelemetrySession, TokenMetrics


def _write_synthetic_gguf(path: Path, *, is_moe: bool = True) -> None:
    """Create a minimal valid GGUF v3 binary file for testing."""
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_items: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, pack_str("bailing_moe" if is_moe else "qwen3")),
        ("general.name", 8, pack_str("Test-Model-Q4_K_M")),
        ("bailing_moe.block_count" if is_moe else "qwen3.block_count", 4, struct.pack("<I", 28)),
        ("bailing_moe.embedding_length" if is_moe else "qwen3.embedding_length", 4, struct.pack("<I", 1536)),
        ("bailing_moe.attention.head_count" if is_moe else "qwen3.attention.head_count", 4, struct.pack("<I", 12)),
        ("bailing_moe.attention.head_count_kv" if is_moe else "qwen3.attention.head_count_kv", 4, struct.pack("<I", 4)),
    ]
    if is_moe:
        kv_items.append(("bailing_moe.expert_count", 4, struct.pack("<I", 64)))
        kv_items.append(("bailing_moe.expert_used_count", 4, struct.pack("<I", 6)))

    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 1, len(kv_items)))
        for k, vtype, payload in kv_items:
            f.write(pack_str(k))
            f.write(struct.pack("<I", vtype))
            f.write(payload)
        # 1 tensor descriptor (Q4_K = 12)
        f.write(pack_str("blk.0.attn_q.weight"))
        f.write(struct.pack("<IQQ", 2, 1536, 1536))
        f.write(struct.pack("<IQ", 12, 0))
        # Dummy tensor bytes
        f.write(b"\xab" * 4096)


class FireWebCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_gguf_inspect_and_convert_to_fwb(self) -> None:
        gguf_path = self.tmp_path / "ling_test.gguf"
        fwb_path = self.tmp_path / "ling_test.fwb"
        _write_synthetic_gguf(gguf_path, is_moe=True)

        meta = inspect_gguf(gguf_path)
        self.assertEqual(meta.format, "gguf")
        self.assertTrue(meta.is_moe)
        self.assertEqual(meta.n_experts, 64)
        self.assertEqual(meta.n_active_experts, 6)
        self.assertEqual(meta.quantization, "Q4_K")

        res = convert_gguf_to_fwb(str(gguf_path), str(fwb_path), alignment=64)
        self.assertTrue(fwb_path.exists())
        self.assertGreater(res.output_bytes, res.source_bytes)

        fwb_meta = inspect_fwb(fwb_path)
        self.assertEqual(fwb_meta.format, "fwb")
        self.assertEqual(fwb_meta.name, "Test-Model-Q4_K_M")
        self.assertTrue(fwb_meta.is_moe)
        self.assertEqual(fwb_meta.alignment, 64)

    def test_offload_planner_weak_hardware_27b(self) -> None:
        hw = HardwareSnapshot(
            timestamp=0.0,
            gpu_name="NVIDIA GeForce RTX 3050",
            vram_total_mib=8192.0,
            vram_used_mib=3725.0,
            vram_free_mib=4467.0,
            gpu_util_pct=5.0,
            gpu_temp_c=45.0,
            ram_total_mib=16384.0,
            ram_used_mib=6000.0,
            ram_free_mib=10384.0,
            process_ram_mib=120.0,
            cpu_cores=12,
            has_gpu=True,
        )
        meta = inspect_model("qwen3-27b")
        plan = plan_offload(meta, hw, context_length=4096, kv_quant="Q8_0")
        self.assertLessEqual(plan.total_vram_mib, hw.vram_free_mib)
        self.assertGreater(plan.n_vram + plan.n_hybrid, 0)
        self.assertGreater(plan.n_ram, 0)
        self.assertTrue(any(l.residency == Residency.RAM for l in plan.layers))

    def test_token_metrics_and_telemetry_session(self) -> None:
        m = TokenMetrics()
        m.start(prompt_tokens=32)
        for _ in range(10):
            m.record_token()
        self.assertEqual(m.generated_tokens, 10)
        self.assertGreaterEqual(m.ttft_ms, 0.0)

        with TelemetrySession(sample_interval_s=0.05) as sess:
            sess.set_simulated_footprint(1500.0, 2048.0)
            snap, peak_vram, peak_ram = sess.snapshot()
            self.assertGreaterEqual(peak_vram, snap.vram_used_mib)
            self.assertGreater(peak_ram, 0.0)

    def test_cli_commands_end_to_end(self) -> None:
        gguf_path = self.tmp_path / "mini.gguf"
        fwb_path = self.tmp_path / "mini.fwb"
        report_path = self.tmp_path / "bench.json"
        _write_synthetic_gguf(gguf_path, is_moe=False)

        r_info = self.runner.invoke(app, ["info", "ling-3.0-tiny", "--json"])
        self.assertEqual(r_info.exit_code, 0, r_info.output)
        info_json = json.loads(r_info.output)
        self.assertEqual(info_json["model"]["architecture"], "bailing_moe")

        r_conv = self.runner.invoke(app, ["convert", str(gguf_path), str(fwb_path)])
        self.assertEqual(r_conv.exit_code, 0, r_conv.output)
        self.assertTrue(fwb_path.exists())

        r_run = self.runner.invoke(app, ["run", "ling-3.0-tiny", "-p", "hello fireweb", "--instant"])
        self.assertEqual(r_run.exit_code, 0, r_run.output)
        self.assertIn("Telemetry:", r_run.output)

        r_bench = self.runner.invoke(
            app, ["bench", "qwen3-4b", "--runs", "2", "--gen-tokens", "16", "--instant", "--json-out", str(report_path)]
        )
        self.assertEqual(r_bench.exit_code, 0, r_bench.output)
        self.assertTrue(report_path.exists())
        bench_data = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(len(bench_data["runs"]), 2)

    def test_chat_slash_commands(self) -> None:
        meta = inspect_model("ling-3.0-tiny")
        hw = HardwareSnapshot(0.0, "RTX 3050", 8192.0, 3000.0, 5192.0, 0.0, 40.0, 16384.0, 6000.0, 10384.0, 100.0, 8, True)
        plan = plan_offload(meta, hw)
        state = ChatSessionState(meta=meta, plan=plan)
        console = Console(record=True, width=100)
        export_file = self.tmp_path / "chat.md"

        with TelemetrySession(sample_interval_s=0.1) as tel:
            for cmd, expect_exit in [
                ("/help", False),
                ("/layers", False),
                ("/kv", False),
                ("/stats", False),
                (f"/export {export_file}", False),
                ("/clear", False),
                ("/exit", True),
            ]:
                handled, should_exit = handle_slash_command(cmd, state, tel, console)
                self.assertTrue(handled)
                self.assertEqual(should_exit, expect_exit)
        self.assertTrue(export_file.exists())


if __name__ == "__main__":
    unittest.main()
