"""End-to-end tests for the FireWeb transformers-compatible Python API."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import threading
import unittest

from fireweb import (
    AutoModelForCausalLM,
    AutoTokenizer,
    FWBReader,
    FireWebConfig,
    FireWebMaster,
    FireWebModel,
    FireWebTokenizer,
    TextIteratorStreamer,
    pipeline,
)
from fireweb.master import GGUF_MAGIC
from fireweb.server import create_app


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(path: Path, *, is_moe: bool = False) -> Path:
    """Create a valid minimal GGUF v3 file (dense or MoE) for testing."""
    arch = "ling" if is_moe else "qwen3"
    tokens = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "Hello", " world", "!", " Fire", "Web"]
    kv: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_gguf_str(arch)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", 2048)),
        (f"{arch}.block_count", 4, struct.pack("<I", 28 if is_moe else 24)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", 16)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 4)),
        (f"{arch}.feed_forward_length", 4, struct.pack("<I", 5632)),
        (f"{arch}.context_length", 4, struct.pack("<I", 8192)),
        ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)),
        ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)),
    ]
    if is_moe:
        kv.extend(
            [
                (f"{arch}.expert_count", 4, struct.pack("<I", 64)),
                (f"{arch}.expert_used_count", 4, struct.pack("<I", 6)),
                (f"{arch}.expert_shared_count", 4, struct.pack("<I", 2)),
                (f"{arch}.expert_feed_forward_length", 4, struct.pack("<I", 1408)),
            ]
        )

    # Array of strings for tokenizer.ggml.tokens (type 9 = ARRAY, elem_type 8 = STRING)
    tok_array = struct.pack("<IQ", 8, len(tokens)) + b"".join(_pack_gguf_str(t) for t in tokens)
    kv.append(("tokenizer.ggml.tokens", 9, tok_array))

    # One Q4_K (type 12) tensor of shape [256, 1] -> 1 block = 144 bytes
    tensors = [("blk.0.attn_q.weight", [256, 1], 12, 0, b"\xaa" * 144)]

    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<I", 3))  # GGUF v3
    buf.extend(struct.pack("<Q", len(tensors)))
    buf.extend(struct.pack("<Q", len(kv)))
    for key, vtype, val_bytes in kv:
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(val_bytes)

    for name, dims, ggml_type, rel_off, _ in tensors:
        buf.extend(_pack_gguf_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<I", ggml_type))
        buf.extend(struct.pack("<Q", rel_off))

    # Align to 32 bytes
    while len(buf) % 32 != 0:
        buf.append(0)
    for _, _, _, _, raw in tensors:
        buf.extend(raw)

    path.write_bytes(bytes(buf))
    return path


def test_gguf_auto_conversion_and_mmap_alignment(tmp_path: Path) -> None:
    gguf_path = _write_synthetic_gguf(tmp_path / "qwen3-4b-q4_k_m.gguf", is_moe=False)
    cache_dir = tmp_path / "fwb_cache"

    resolved = FireWebMaster.resolve(gguf_path, cache_dir=cache_dir)
    assert resolved.converted_from_gguf is True
    assert resolved.fwb_path.exists()
    assert resolved.config.model_type == "qwen3"
    assert not resolved.config.is_moe

    with FWBReader(resolved.fwb_path) as reader:
        assert reader.data_offset % 4096 == 0
        assert "blk.0.attn_q.weight" in reader.tensors
        view = reader.get_tensor_view("blk.0.attn_q.weight")
        assert bytes(view) == b"\xaa" * 144
        del view

    # Second resolve should hit cache directly
    resolved2 = FireWebMaster.resolve(resolved.fwb_path)
    assert resolved2.converted_from_gguf is False


def test_moe_config_and_hybrid_execution_plan(tmp_path: Path) -> None:
    moe_gguf = _write_synthetic_gguf(tmp_path / "ling-3.0-tiny-q4_k_m.gguf", is_moe=True)
    cache_dir = tmp_path / "cache"

    with AutoModelForCausalLM.from_pretrained(
        moe_gguf,
        vram_budget_gb=7.2,
        ram_budget_gb=14.0,
        cache_dir=cache_dir,
    ) as model:
        assert model.config.is_moe
        assert model.config.moe is not None
        assert model.config.moe.num_experts == 64
        assert model.config.moe.num_experts_per_tok == 6
        assert model.config.moe.num_shared_experts == 2
        plan = model.execution_plan
        assert plan.is_moe
        assert plan.vram_experts_per_layer >= 1
        assert "MoE" in model.memory_summary()

        tok = AutoTokenizer.from_pretrained(model.fwb_path)
        enc = tok(["Hello", "Hello FireWeb!"], padding=True, return_tensors="pt")
        assert enc.input_ids.shape[0] == 2
        assert enc.attention_mask.shape == enc.input_ids.shape

        out = model.generate(enc.input_ids[:1], max_new_tokens=6, do_sample=False, return_dict_in_generate=True)
        assert out.sequences.shape[1] > enc.input_ids.shape[1]
        assert out.stats[0].expert_cache_hits + out.stats[0].expert_cache_misses > 0


def test_streaming_and_pipeline(tmp_path: Path) -> None:
    gguf_path = _write_synthetic_gguf(tmp_path / "dense.gguf", is_moe=False)
    model = FireWebModel.from_pretrained(gguf_path, cache_dir=tmp_path / "cache")
    tokenizer = FireWebTokenizer.from_pretrained(model.fwb_path)

    # 1. TextIteratorStreamer in background thread
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hello!"}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, timeout=5.0)
    t = threading.Thread(
        target=model.generate,
        kwargs={"input_ids": prompt_ids, "max_new_tokens": 5, "streamer": streamer, "do_sample": False},
    )
    t.start()
    chunks = list(streamer)
    t.join(timeout=5.0)
    assert isinstance(chunks, list)

    # 2. Direct stream_generate()
    direct_chunks = list(model.stream_generate(prompt_ids, tokenizer=tokenizer, max_new_tokens=5, do_sample=False))
    assert len(direct_chunks) <= 5

    # 3. pipeline("text-generation", ...)
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    res = pipe("Hello", max_new_tokens=4, do_sample=False)
    assert len(res) == 1
    assert "generated_text" in res[0]
    model.close()


def test_openai_server_endpoints_and_sse(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    gguf_path = _write_synthetic_gguf(tmp_path / "srv.gguf", is_moe=True)
    model = FireWebModel.from_pretrained(gguf_path, cache_dir=tmp_path / "cache")
    tokenizer = FireWebTokenizer.from_pretrained(model.fwb_path)
    app = create_app(model, tokenizer, model_name="ling-3.0-tiny")
    client = TestClient(app)

    try:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["is_moe"] is True

        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        assert r_models.json()["data"][0]["id"] == "ling-3.0-tiny"

        r_chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "ling-3.0-tiny",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 5,
                "temperature": 0.0,
                "stream": False,
            },
        )
        assert r_chat.status_code == 200, r_chat.text
        body = r_chat.json()
        assert body["choices"][0]["message"]["role"] == "assistant"
        assert body["usage"]["total_tokens"] >= body["usage"]["prompt_tokens"]

        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "ling-3.0-tiny",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            lines = [ln for ln in resp.iter_lines() if ln]
            assert lines[-1] == "data: [DONE]"
            first_payload = json.loads(lines[0].removeprefix("data: "))
            assert first_payload["object"] == "chat.completion.chunk"
    finally:
        model.close()


_fn_gguf = test_gguf_auto_conversion_and_mmap_alignment
_fn_moe = test_moe_config_and_hybrid_execution_plan
_fn_stream = test_streaming_and_pipeline
_fn_server = test_openai_server_endpoints_and_sse


class TestFireWebAPI(unittest.TestCase):
    def test_gguf_auto_conversion_and_mmap_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _fn_gguf(Path(td))

    def test_moe_config_and_hybrid_execution_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _fn_moe(Path(td))

    def test_streaming_and_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _fn_stream(Path(td))

    def test_openai_server_endpoints_and_sse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _fn_server(Path(td))


if __name__ == "__main__":
    unittest.main()
