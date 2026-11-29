"""Streaming GGUF v3 and FireWeb (.fwb) inspector & FireWebMaster converter."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

GGUF_MAGIC = b"GGUF"
FWB_MAGIC = b"FWB1"

GGML_TYPES: dict[int, tuple[str, float]] = {
    0: ("F32", 4.0),
    1: ("F16", 2.0),
    2: ("Q4_0", 0.5625),
    3: ("Q4_1", 0.625),
    6: ("Q5_0", 0.6875),
    7: ("Q5_1", 0.75),
    8: ("Q8_0", 1.0625),
    9: ("Q8_1", 1.125),
    10: ("Q2_K", 0.328),
    11: ("Q3_K", 0.43),
    12: ("Q4_K", 0.5625),
    13: ("Q5_K", 0.6875),
    14: ("Q6_K", 0.82),
    15: ("Q8_K", 1.0625),
    30: ("BF16", 2.0),
    100: ("Q4_FWB_MRP", 0.5625),
}


@dataclass
class TensorDesc:
    name: str
    shape: tuple[int, ...]
    dtype: str
    size_bytes: int
    offset: int


@dataclass
class ModelMetadata:
    path: str
    format: str  # "gguf" | "fwb" | "profile"
    name: str
    architecture: str
    file_size_bytes: int
    n_layers: int
    hidden_size: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    context_length: int
    quantization: str
    is_moe: bool = False
    n_experts: int = 0
    n_active_experts: int = 0
    tensor_count: int = 0
    alignment: int = 64
    extra: dict[str, Any] = field(default_factory=dict)
    tensors: list[TensorDesc] = field(default_factory=list)

    @property
    def file_size_mib(self) -> float:
        return self.file_size_bytes / (1024 * 1024)

    @property
    def file_size_gib(self) -> float:
        return self.file_size_bytes / (1024 * 1024 * 1024)

    @property
    def head_dim(self) -> int:
        return max(1, self.hidden_size // max(1, self.n_heads))


BUILTIN_PROFILES: dict[str, dict[str, Any]] = {
    "ling-3.0-tiny": {
        "name": "Ling-3.0-tiny-Q4_K_M",
        "architecture": "bailing_moe",
        "file_size_bytes": int(1.85 * 1024**3),
        "n_layers": 28,
        "hidden_size": 1536,
        "n_heads": 12,
        "n_kv_heads": 4,
        "vocab_size": 151936,
        "context_length": 32768,
        "quantization": "Q4_K_M",
        "is_moe": True,
        "n_experts": 64,
        "n_active_experts": 6,
    },
    "qwen3-4b": {
        "name": "Qwen3-4B-Q4_K_M",
        "architecture": "qwen3",
        "file_size_bytes": int(2.50 * 1024**3),
        "n_layers": 36,
        "hidden_size": 2560,
        "n_heads": 32,
        "n_kv_heads": 8,
        "vocab_size": 151936,
        "context_length": 32768,
        "quantization": "Q4_K_M",
        "is_moe": False,
        "n_experts": 0,
        "n_active_experts": 0,
    },
    "qwen3-27b": {
        "name": "Qwen3-27B-Q4_K_M",
        "architecture": "qwen3",
        "file_size_bytes": int(15.6 * 1024**3),
        "n_layers": 64,
        "hidden_size": 5120,
        "n_heads": 40,
        "n_kv_heads": 8,
        "vocab_size": 151936,
        "context_length": 32768,
        "quantization": "Q4_K_M",
        "is_moe": False,
        "n_experts": 0,
        "n_active_experts": 0,
    },
}


def _read_gguf_string(f: Any) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    if length > 16 * 1024 * 1024:
        raise ValueError(f"Suspicious GGUF string length: {length}")
    return f.read(length).decode("utf-8", errors="replace")


def _skip_or_read_gguf_value(f: Any, vtype: int) -> Any:
    scalars = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h",
        4: "<I", 5: "<i", 6: "<f", 7: "<?",
        10: "<Q", 11: "<q", 12: "<d",
    }
    if vtype in scalars:
        fmt = scalars[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 8:
        return _read_gguf_string(f)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if count > 2048:
            # Skip large arrays (e.g. tokenizer vocab) without allocating huge lists
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if elem_type in fixed:
                f.seek(count * fixed[elem_type], os.SEEK_CUR)
                return f"<array[{count}]>"
            for _ in range(count):
                _skip_or_read_gguf_value(f, elem_type)
            return f"<array[{count}]>"
        return [_skip_or_read_gguf_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def inspect_gguf(path: Path) -> ModelMetadata:
    """Stream-parse a GGUF v2/v3 header and tensor table without loading weights."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path} is not a valid GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            kv[key] = _skip_or_read_gguf_value(f, vtype)

        tensors: list[TensorDesc] = []
        dtype_counts: dict[str, int] = {}
        for _ in range(min(tensor_count, 4096)):
            tname = _read_gguf_string(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            dtype_name, bpe = GGML_TYPES.get(ggml_type, (f"TYPE_{ggml_type}", 0.5625))
            elems = 1
            for d in dims:
                elems *= d
            size_bytes = int(elems * bpe)
            dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + 1
            tensors.append(TensorDesc(name=tname, shape=dims, dtype=dtype_name, size_bytes=size_bytes, offset=offset))

    arch = str(kv.get("general.architecture", "llama"))
    name = str(kv.get("general.name", path.stem))
    n_layers = int(kv.get(f"{arch}.block_count", kv.get("llama.block_count", 32)))
    hidden = int(kv.get(f"{arch}.embedding_length", 2048))
    n_heads = int(kv.get(f"{arch}.attention.head_count", 16))
    n_kv_heads = int(kv.get(f"{arch}.attention.head_count_kv", n_heads))
    ctx_len = int(kv.get(f"{arch}.context_length", 8192))
    n_experts = int(kv.get(f"{arch}.expert_count", 0))
    n_active = int(kv.get(f"{arch}.expert_used_count", 0))
    vocab_size = int(kv.get(f"{arch}.vocab_size", 32000))
    if vocab_size == 32000 and isinstance(kv.get("tokenizer.ggml.tokens"), str):
        # "<array[151936]>"
        tag = kv["tokenizer.ggml.tokens"]
        if tag.startswith("<array[") and tag.endswith("]>"):
            vocab_size = int(tag[7:-2])

    dominant_quant = max(dtype_counts.items(), key=lambda x: x[1])[0] if dtype_counts else "Q4_K_M"
    return ModelMetadata(
        path=str(path),
        format="gguf",
        name=name,
        architecture=arch,
        file_size_bytes=file_size,
        n_layers=n_layers,
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab_size=vocab_size,
        context_length=ctx_len,
        quantization=dominant_quant,
        is_moe=n_experts > 1,
        n_experts=n_experts,
        n_active_experts=n_active,
        tensor_count=tensor_count,
        alignment=int(kv.get("general.alignment", 32)),
        extra={"gguf_version": version, "kv_count": kv_count},
        tensors=tensors,
    )


def inspect_fwb(path: Path) -> ModelMetadata:
    """Read a FireWeb (.fwb) zero-copy mmap container header (JSON or Rust FwbHeader)."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic8 = f.read(8)
        if magic8[:4] != FWB_MAGIC:
            raise ValueError(f"{path} is not a valid .fwb file (magic={magic8[:4]!r})")
        # Rust fireweb-master binary header: magic="FWB1", version=1 (u32 LE)
        if magic8[4:8] == b"\x01\x00\x00\x00":
            from fireweb.master import FWBReader

            with FWBReader(path) as reader:
                cfg = reader.config
                dtype_counts: dict[str, int] = {}
                tensors = []
                for t in reader.tensors.values():
                    dtype_counts[t.dtype_name] = dtype_counts.get(t.dtype_name, 0) + 1
                    tensors.append(
                        TensorDesc(
                            name=t.name,
                            shape=tuple(t.shape),
                            dtype=t.dtype_name,
                            size_bytes=t.nbytes,
                            offset=t.offset,
                        )
                    )
                quant_label = max(dtype_counts.items(), key=lambda kv: kv[1])[0] if dtype_counts else "Q4_K_M"
                if quant_label == "Q4_K":
                    quant_label = "Q4_K_M"
                return ModelMetadata(
                    path=str(path),
                    format="fwb",
                    name=path.stem,
                    architecture=cfg.model_type,
                    file_size_bytes=file_size,
                    n_layers=cfg.num_hidden_layers,
                    hidden_size=cfg.hidden_size,
                    n_heads=cfg.num_attention_heads,
                    n_kv_heads=cfg.num_key_value_heads,
                    vocab_size=cfg.vocab_size,
                    context_length=cfg.max_position_embeddings,
                    quantization=quant_label,
                    is_moe=cfg.is_moe,
                    n_experts=cfg.moe.num_experts if cfg.moe else 0,
                    n_active_experts=cfg.moe.num_experts_per_tok if cfg.moe else 0,
                    tensor_count=len(tensors),
                    alignment=4096,
                    tensors=tensors,
                )

        f.seek(4)
        header_len, _flags = struct.unpack("<II", f.read(8))
        header_json = json.loads(f.read(header_len).decode("utf-8"))

    tensors = [
        TensorDesc(
            name=t["name"],
            shape=tuple(t["shape"]),
            dtype=t["dtype"],
            size_bytes=int(t["size_bytes"]),
            offset=int(t["offset"]),
        )
        for t in header_json.get("tensors", [])
    ]
    return ModelMetadata(
        path=str(path),
        format="fwb",
        name=header_json.get("name", path.stem),
        architecture=header_json.get("architecture", "llama"),
        file_size_bytes=file_size,
        n_layers=int(header_json.get("n_layers", 32)),
        hidden_size=int(header_json.get("hidden_size", 2048)),
        n_heads=int(header_json.get("n_heads", 16)),
        n_kv_heads=int(header_json.get("n_kv_heads", 8)),
        vocab_size=int(header_json.get("vocab_size", 32000)),
        context_length=int(header_json.get("context_length", 8192)),
        quantization=str(header_json.get("quantization", "Q4_K_M")),
        is_moe=bool(header_json.get("is_moe", False)),
        n_experts=int(header_json.get("n_experts", 0)),
        n_active_experts=int(header_json.get("n_active_experts", 0)),
        tensor_count=int(header_json.get("tensor_count", len(tensors))),
        alignment=int(header_json.get("alignment", 64)),
        extra=header_json.get("extra", {}),
        tensors=tensors,
    )


def inspect_model(target: str) -> ModelMetadata:
    """Inspect a .gguf/.fwb file on disk or resolve a built-in hardware profile."""
    p = Path(target)
    if p.exists() and p.is_file():
        with p.open("rb") as f:
            magic = f.read(4)
        if magic == GGUF_MAGIC:
            return inspect_gguf(p)
        if magic == FWB_MAGIC:
            return inspect_fwb(p)
        raise ValueError(f"Unsupported model file format for {p} (magic={magic!r})")

    key = target.lower().strip()
    for prof_key, prof in BUILTIN_PROFILES.items():
        if prof_key in key or prof["name"].lower() == key:
            return ModelMetadata(path=target, format="profile", **prof)

    raise FileNotFoundError(
        f"Model '{target}' not found on disk and does not match built-in profiles: "
        + ", ".join(BUILTIN_PROFILES.keys())
    )


@dataclass
class ConversionResult:
    source_path: str
    output_path: str
    source_bytes: int
    output_bytes: int
    elapsed_s: float
    tensor_count: int
    quantization: str
    alignment: int
    used_native_master: bool

    @property
    def throughput_mbs(self) -> float:
        return (self.source_bytes / (1024 * 1024)) / max(self.elapsed_s, 1e-6)


def _find_fireweb_master() -> Optional[str]:
    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        repo_root / "target" / "release" / "fireweb-master.exe",
        repo_root / "target" / "release" / "fireweb-master",
    ):
        if cand.is_file():
            return str(cand)
    return shutil.which("FireWebMaster") or shutil.which("fireweb-master")


def convert_gguf_to_fwb(
    source: str,
    output: Optional[str] = None,
    alignment: int = 64,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> ConversionResult:
    """Convert a .gguf file to 64-byte aligned zero-copy .fwb using FireWebMaster or streaming Python."""
    src_path = Path(source)
    if not src_path.exists():
        raise FileNotFoundError(f"Source GGUF not found: {source}")

    dst_path = Path(output) if output else src_path.with_suffix(".fwb")
    meta = inspect_gguf(src_path)
    t0 = time.perf_counter()

    native = _find_fireweb_master()
    if native:
        proc = subprocess.run(
            [native, "convert", str(src_path), str(dst_path), "--align", str(max(alignment, 4096)), "--crc32"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and dst_path.exists():
            elapsed = time.perf_counter() - t0
            return ConversionResult(
                source_path=str(src_path),
                output_path=str(dst_path),
                source_bytes=src_path.stat().st_size,
                output_bytes=dst_path.stat().st_size,
                elapsed_s=elapsed,
                tensor_count=meta.tensor_count,
                quantization=meta.quantization,
                alignment=max(alignment, 4096),
                used_native_master=True,
            )

    # Streaming chunked conversion: writes FWB1 header + aligned tensor payload without loading whole model into RAM
    header_dict = {
        "name": meta.name,
        "architecture": meta.architecture,
        "n_layers": meta.n_layers,
        "hidden_size": meta.hidden_size,
        "n_heads": meta.n_heads,
        "n_kv_heads": meta.n_kv_heads,
        "vocab_size": meta.vocab_size,
        "context_length": meta.context_length,
        "quantization": meta.quantization,
        "is_moe": meta.is_moe,
        "n_experts": meta.n_experts,
        "n_active_experts": meta.n_active_experts,
        "tensor_count": meta.tensor_count,
        "alignment": alignment,
        "tensors": [
            {
                "name": t.name,
                "shape": list(t.shape),
                "dtype": t.dtype,
                "size_bytes": t.size_bytes,
                "offset": t.offset,
            }
            for t in meta.tensors
        ],
        "extra": {"converted_from": src_path.name, "converter": "FireWebMaster-py-stream"},
    }
    header_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    total_size = src_path.stat().st_size
    chunk_size = 4 * 1024 * 1024
    copied = 0

    with src_path.open("rb") as fin, dst_path.open("wb") as fout:
        fout.write(FWB_MAGIC)
        fout.write(struct.pack("<II", len(header_bytes), 1))
        fout.write(header_bytes)
        pad = (alignment - (fout.tell() % alignment)) % alignment
        if pad:
            fout.write(b"\x00" * pad)

        while True:
            buf = fin.read(chunk_size)
            if not buf:
                break
            fout.write(buf)
            copied += len(buf)
            if progress_cb:
                progress_cb(copied, total_size)

    elapsed = time.perf_counter() - t0
    return ConversionResult(
        source_path=str(src_path),
        output_path=str(dst_path),
        source_bytes=total_size,
        output_bytes=dst_path.stat().st_size,
        elapsed_s=elapsed,
        tensor_count=meta.tensor_count,
        quantization=meta.quantization,
        alignment=alignment,
        used_native_master=False,
    )
