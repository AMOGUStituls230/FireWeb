"""FireWebMaster: .fwb binary reader/writer and streaming GGUF v3 -> .fwb auto-converter."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any, BinaryIO

from .config import FireWebConfig, MoEConfig, OffloadConfig, QuantizationConfig

FWB_MAGIC = b"FWB1\x00\x00\x00\x00"
FWB_VERSION = 1
FWB_HEADER_FMT = "<8sIIIIQQQQQ"  # 8+4+4+4+4+8+8+8+8+8 = 64 bytes
FWB_HEADER_SIZE = struct.calcsize(FWB_HEADER_FMT)
FWB_TENSOR_FMT = "<64sII4QQQQ"  # 64+4+4+32+8+8+8 = 128 bytes
FWB_TENSOR_SIZE = struct.calcsize(FWB_TENSOR_FMT)

GGUF_MAGIC = b"GGUF"

# GGML tensor dtypes (subset matching GGUF v3)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    30: ("BF16", 1, 2),
    100: ("Q4_FWB_MRP", 256, 144),
}


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _tensor_nbytes(ggml_type: int, dims: list[int]) -> int:
    numel = 1
    for d in dims:
        numel *= d
    _, block_size, type_size = GGML_TYPES.get(ggml_type, ("UNKNOWN", 1, 2))
    blocks = (numel + block_size - 1) // block_size
    return blocks * type_size


@dataclass
class TensorInfo:
    """Descriptor for a tensor inside a GGUF or FWB file."""

    name: str
    dtype: int
    dtype_name: str
    shape: list[int]
    offset: int
    nbytes: int


@dataclass
class ResolvedModel:
    """Result of FireWebMaster.resolve(): ready-to-load .fwb path + config + tokenizer data."""

    fwb_path: Path
    config: FireWebConfig
    tokenizer_data: dict[str, Any]
    source_path: str
    converted_from_gguf: bool = False


class GGUFReader:
    """Streaming GGUF v2/v3 parser (metadata + tensor table, zero full-model RAM load)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.version: int = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: list[TensorInfo] = []
        self.data_offset: int = 0
        self._parse()

    def _read_u32(self, f: BinaryIO) -> int:
        return struct.unpack("<I", f.read(4))[0]

    def _read_u64(self, f: BinaryIO) -> int:
        return struct.unpack("<Q", f.read(8))[0]

    def _read_str(self, f: BinaryIO) -> str:
        length = self._read_u64(f)
        return f.read(length).decode("utf-8", errors="replace")

    def _read_value(self, f: BinaryIO, vtype: int, skip_large_arrays: bool = False) -> Any:
        if vtype == 0:
            return struct.unpack("<B", f.read(1))[0]
        if vtype == 1:
            return struct.unpack("<b", f.read(1))[0]
        if vtype == 2:
            return struct.unpack("<H", f.read(2))[0]
        if vtype == 3:
            return struct.unpack("<h", f.read(2))[0]
        if vtype == 4:
            return struct.unpack("<I", f.read(4))[0]
        if vtype == 5:
            return struct.unpack("<i", f.read(4))[0]
        if vtype == 6:
            return struct.unpack("<f", f.read(4))[0]
        if vtype == 7:
            return bool(struct.unpack("<B", f.read(1))[0])
        if vtype == 8:
            return self._read_str(f)
        if vtype == 9:
            elem_type = self._read_u32(f)
            count = self._read_u64(f)
            if skip_large_arrays and count > 100_000 and elem_type != 8:
                elem_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if elem_type in elem_sizes:
                    f.seek(count * elem_sizes[elem_type], os.SEEK_CUR)
                    return []
            return [self._read_value(f, elem_type, skip_large_arrays) for _ in range(count)]
        if vtype == 10:
            return struct.unpack("<Q", f.read(8))[0]
        if vtype == 11:
            return struct.unpack("<q", f.read(8))[0]
        if vtype == 12:
            return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")

    def _parse(self) -> None:
        with self.path.open("rb") as f:
            magic = f.read(4)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Not a valid GGUF file: {self.path} (magic={magic!r})")
            self.version = self._read_u32(f)
            if self.version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version: {self.version}")

            tensor_count = self._read_u64(f)
            kv_count = self._read_u64(f)

            for _ in range(kv_count):
                key = self._read_str(f)
                vtype = self._read_u32(f)
                self.metadata[key] = self._read_value(f, vtype)

            raw_tensors: list[tuple[str, list[int], int, int]] = []
            for _ in range(tensor_count):
                name = self._read_str(f)
                ndim = self._read_u32(f)
                dims = [self._read_u64(f) for _ in range(ndim)]
                ggml_type = self._read_u32(f)
                rel_offset = self._read_u64(f)
                raw_tensors.append((name, dims, ggml_type, rel_offset))

            alignment = int(self.metadata.get("general.alignment", 32))
            self.data_offset = _align_up(f.tell(), alignment)

            for name, dims, ggml_type, rel_offset in raw_tensors:
                dtype_name = GGML_TYPES.get(ggml_type, ("UNKNOWN", 1, 2))[0]
                nbytes = _tensor_nbytes(ggml_type, dims)
                self.tensors.append(
                    TensorInfo(
                        name=name,
                        dtype=ggml_type,
                        dtype_name=dtype_name,
                        shape=dims,
                        offset=self.data_offset + rel_offset,
                        nbytes=nbytes,
                    )
                )

    def extract_config(self) -> FireWebConfig:
        """Map GGUF metadata keys into a FireWebConfig (dense or MoE)."""
        md = self.metadata
        arch = str(md.get("general.architecture", "llama"))

        def get_arch(suffix: str, default: Any = None) -> Any:
            return md.get(f"{arch}.{suffix}", md.get(f"llama.{suffix}", default))

        tokens = md.get("tokenizer.ggml.tokens") or []
        vocab_size = int(get_arch("vocab_size", len(tokens) or 32000))
        hidden_size = int(get_arch("embedding_length", 2048))
        num_layers = int(get_arch("block_count", 24))
        num_heads = int(get_arch("attention.head_count", 16))
        num_kv_heads = int(get_arch("attention.head_count_kv", num_heads))
        inter_size = int(get_arch("feed_forward_length", hidden_size * 4))
        max_pos = int(get_arch("context_length", 8192))
        rope_theta = float(get_arch("rope.freq_base", 10000.0))
        rms_eps = float(get_arch("attention.layer_norm_rms_epsilon", 1e-6))

        expert_count = int(get_arch("expert_count", 0) or 0)
        moe_cfg = None
        if expert_count > 0:
            moe_cfg = MoEConfig(
                num_experts=expert_count,
                num_experts_per_tok=int(get_arch("expert_used_count", 2) or 2),
                num_shared_experts=int(get_arch("expert_shared_count", 0) or 0),
                expert_intermediate_size=int(get_arch("expert_feed_forward_length", inter_size) or inter_size),
            )

        # Infer primary weight quant type from tensor dtypes
        quant_type = "Q4_K_M"
        bits = 4
        for t in self.tensors:
            if "ffn" in t.name or "attn_q" in t.name or "wq" in t.name:
                quant_type = t.dtype_name
                if "Q8" in quant_type:
                    bits = 8
                elif "Q6" in quant_type:
                    bits = 6
                elif "F16" in quant_type or "BF16" in quant_type:
                    bits = 16
                elif "F32" in quant_type:
                    bits = 32
                break

        return FireWebConfig(
            architectures=[f"{arch.capitalize()}ForCausalLM"],
            model_type=arch,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            max_position_embeddings=max_pos,
            rope_theta=rope_theta,
            rms_norm_eps=rms_eps,
            bos_token_id=int(md.get("tokenizer.ggml.bos_token_id", 1)),
            eos_token_id=int(md.get("tokenizer.ggml.eos_token_id", 2)),
            pad_token_id=int(md.get("tokenizer.ggml.padding_token_id", md.get("tokenizer.ggml.eos_token_id", 2))),
            chat_template=md.get("tokenizer.chat_template"),
            quantization=QuantizationConfig(bits=bits, quant_type=quant_type),
            moe=moe_cfg,
        )

    def extract_tokenizer_data(self) -> dict[str, Any]:
        md = self.metadata
        return {
            "model_type": md.get("tokenizer.ggml.model", "gpt2"),
            "tokens": md.get("tokenizer.ggml.tokens", []),
            "merges": md.get("tokenizer.ggml.merges", []),
            "scores": md.get("tokenizer.ggml.scores", []),
            "bos_token_id": md.get("tokenizer.ggml.bos_token_id", 1),
            "eos_token_id": md.get("tokenizer.ggml.eos_token_id", 2),
            "unk_token_id": md.get("tokenizer.ggml.unknown_token_id", 0),
            "pad_token_id": md.get("tokenizer.ggml.padding_token_id"),
            "chat_template": md.get("tokenizer.chat_template"),
        }


class FWBWriter:
    """Streaming writer for 4096-byte page-aligned `.fwb` v1 binary files."""

    def __init__(
        self,
        out_path: str | Path,
        config: FireWebConfig,
        tokenizer_data: dict[str, Any] | None = None,
        source_info: dict[str, Any] | None = None,
    ) -> None:
        self.out_path = Path(out_path)
        self.config = config
        self.tokenizer_data = tokenizer_data or {}
        self.source_info = source_info or {}

    def write_from_tensors(
        self,
        tensors: list[tuple[str, int, list[int], bytes | memoryview]],
    ) -> Path:
        """Write an in-memory list of tensors (useful for tests & small models)."""
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        meta_bytes = json.dumps(
            {
                "config": self.config.to_dict(),
                "tokenizer": self.tokenizer_data,
                "source": self.source_info,
            }
        ).encode("utf-8")

        metadata_offset = FWB_HEADER_SIZE
        tensor_table_offset = _align_up(metadata_offset + len(meta_bytes), 64)
        tensor_table_bytes = len(tensors) * FWB_TENSOR_SIZE
        data_offset = _align_up(tensor_table_offset + tensor_table_bytes, 4096)

        flags = 0
        if self.config.is_moe:
            flags |= 1
        if self.config.quantization.bits < 16:
            flags |= 2

        cur_offset = data_offset
        table_entries: list[bytes] = []
        padded_offsets: list[int] = []
        for name, dtype, shape, raw in tensors:
            cur_offset = _align_up(cur_offset, 64)
            padded_offsets.append(cur_offset)
            s = list(shape[:4]) + [1] * max(0, 4 - len(shape))
            name_b = name.encode("utf-8")[:63]
            entry = struct.pack(
                FWB_TENSOR_FMT,
                name_b,
                dtype,
                len(shape),
                s[0],
                s[1],
                s[2],
                s[3],
                cur_offset,
                len(raw),
                0,
            )
            table_entries.append(entry)
            cur_offset += len(raw)

        header = struct.pack(
            FWB_HEADER_FMT,
            FWB_MAGIC,
            FWB_VERSION,
            flags,
            FWB_HEADER_SIZE,
            metadata_offset,
            len(meta_bytes),
            tensor_table_offset,
            len(tensors),
            data_offset,
            cur_offset,
        )

        with self.out_path.open("wb") as f:
            f.write(header)
            f.write(meta_bytes)
            f.seek(tensor_table_offset)
            for entry in table_entries:
                f.write(entry)
            for (_, _, _, raw), off in zip(tensors, padded_offsets):
                f.seek(off)
                f.write(raw)
        return self.out_path

    def write_from_gguf(self, gguf: GGUFReader, chunk_size: int = 4 * 1024 * 1024) -> Path:
        """Stream tensors from a GGUFReader into a `.fwb` file with O(chunk_size) RAM."""
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        meta_bytes = json.dumps(
            {
                "config": self.config.to_dict(),
                "tokenizer": self.tokenizer_data,
                "source": self.source_info,
            }
        ).encode("utf-8")

        metadata_offset = FWB_HEADER_SIZE
        tensor_table_offset = _align_up(metadata_offset + len(meta_bytes), 64)
        tensor_table_bytes = len(gguf.tensors) * FWB_TENSOR_SIZE
        data_offset = _align_up(tensor_table_offset + tensor_table_bytes, 4096)

        flags = 0
        if self.config.is_moe:
            flags |= 1
        if self.config.quantization.bits < 16:
            flags |= 2

        cur_offset = data_offset
        table_entries: list[bytes] = []
        dst_offsets: list[int] = []
        for t in gguf.tensors:
            cur_offset = _align_up(cur_offset, 64)
            dst_offsets.append(cur_offset)
            s = list(t.shape[:4]) + [1] * max(0, 4 - len(t.shape))
            entry = struct.pack(
                FWB_TENSOR_FMT,
                t.name.encode("utf-8")[:63],
                t.dtype,
                len(t.shape),
                s[0],
                s[1],
                s[2],
                s[3],
                cur_offset,
                t.nbytes,
                0,
            )
            table_entries.append(entry)
            cur_offset += t.nbytes

        header = struct.pack(
            FWB_HEADER_FMT,
            FWB_MAGIC,
            FWB_VERSION,
            flags,
            FWB_HEADER_SIZE,
            metadata_offset,
            len(meta_bytes),
            tensor_table_offset,
            len(gguf.tensors),
            data_offset,
            cur_offset,
        )

        with gguf.path.open("rb") as src, self.out_path.open("wb") as dst:
            dst.write(header)
            dst.write(meta_bytes)
            dst.seek(tensor_table_offset)
            for entry in table_entries:
                dst.write(entry)

            for t, dst_off in zip(gguf.tensors, dst_offsets):
                src.seek(t.offset)
                dst.seek(dst_off)
                remaining = t.nbytes
                while remaining > 0:
                    buf = src.read(min(chunk_size, remaining))
                    if not buf:
                        break
                    dst.write(buf)
                    remaining -= len(buf)

        return self.out_path


class FWBReader:
    """Zero-copy mmap reader for `.fwb` v1 binary files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            magic8 = self._mmap[:8]
            if magic8 == FWB_MAGIC:
                self._init_json_fwb()
            elif magic8[:4] == b"FWB1" and struct.unpack("<I", magic8[4:8])[0] == 1:
                self._init_rust_fwb()
            else:
                raise ValueError(f"Invalid .fwb magic in {self.path}: {magic8!r}")
        except Exception:
            self.close()
            raise

    def _init_json_fwb(self) -> None:
        header = struct.unpack(FWB_HEADER_FMT, self._mmap[:FWB_HEADER_SIZE])
        (
            _magic,
            self.version,
            self.flags,
            _hdr_size,
            meta_off,
            meta_size,
            table_off,
            tensor_count,
            self.data_offset,
            self.total_size,
        ) = header

        meta_raw = self._mmap[meta_off : meta_off + meta_size].decode("utf-8")
        self._meta: dict[str, Any] = json.loads(meta_raw)
        self.config = FireWebConfig.from_dict(self._meta.get("config", {}))
        self.tokenizer_data: dict[str, Any] = self._meta.get("tokenizer", {})
        self.tensors: dict[str, TensorInfo] = {}

        for i in range(tensor_count):
            off = table_off + i * FWB_TENSOR_SIZE
            name_b, dtype, ndim, s0, s1, s2, s3, t_off, nbytes, _ = struct.unpack(
                FWB_TENSOR_FMT, self._mmap[off : off + FWB_TENSOR_SIZE]
            )
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            shape = [s0, s1, s2, s3][:ndim]
            dtype_name = GGML_TYPES.get(dtype, ("UNKNOWN", 1, 2))[0]
            self.tensors[name] = TensorInfo(
                name=name,
                dtype=dtype,
                dtype_name=dtype_name,
                shape=shape,
                offset=t_off,
                nbytes=nbytes,
            )

    @staticmethod
    def _read_rust_kv_section(buf: bytes | mmap.mmap, offset: int) -> dict[str, Any]:
        pos = offset
        (count,) = struct.unpack_from("<I", buf, pos)
        pos += 4

        def read_payload(tid: int) -> Any:
            nonlocal pos
            if tid == 0:
                val = buf[pos]
                pos += 1
                return val
            if tid == 1:
                (val,) = struct.unpack_from("<b", buf, pos)
                pos += 1
                return val
            if tid == 2:
                (val,) = struct.unpack_from("<H", buf, pos)
                pos += 2
                return val
            if tid == 3:
                (val,) = struct.unpack_from("<h", buf, pos)
                pos += 2
                return val
            if tid == 4:
                (val,) = struct.unpack_from("<I", buf, pos)
                pos += 4
                return val
            if tid == 5:
                (val,) = struct.unpack_from("<i", buf, pos)
                pos += 4
                return val
            if tid == 6:
                (val,) = struct.unpack_from("<f", buf, pos)
                pos += 4
                return val
            if tid == 7:
                val = bool(buf[pos])
                pos += 1
                return val
            if tid == 8:
                (slen,) = struct.unpack_from("<I", buf, pos)
                pos += 4
                s = bytes(buf[pos : pos + slen]).decode("utf-8", errors="replace")
                pos += slen
                return s
            if tid == 9:
                elem_tid, arr_len = struct.unpack_from("<II", buf, pos)
                pos += 8
                return [read_payload(elem_tid) for _ in range(arr_len)]
            if tid == 10:
                (val,) = struct.unpack_from("<Q", buf, pos)
                pos += 8
                return val
            if tid == 11:
                (val,) = struct.unpack_from("<q", buf, pos)
                pos += 8
                return val
            if tid == 12:
                (val,) = struct.unpack_from("<d", buf, pos)
                pos += 8
                return val
            raise ValueError(f"Unsupported Rust FWB metadata type: {tid}")

        out: dict[str, Any] = {}
        for _ in range(count):
            (klen,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            key = bytes(buf[pos : pos + klen]).decode("utf-8", errors="replace")
            pos += klen
            (tid,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            out[key] = read_payload(tid)
        return out

    def _init_rust_fwb(self) -> None:
        # Parse 128-byte FwbHeader produced by Rust `fireweb-master`
        (
            _magic,
            self.version,
            self.flags,
            _alignment,
            arch_id,
            n_layers,
            n_experts,
            n_experts_used,
            n_shared_experts,
            vocab_size,
            _header_crc32,
            tensor_count,
            meta_off,
            meta_size,
            tok_off,
            tok_size,
            _layer_idx_off,
            _layer_idx_size,
            tensor_idx_off,
            _tensor_idx_size,
            self.data_offset,
            data_size,
        ) = struct.unpack("<4sIIIIIIIHHIQQQQQQQQQQQ", self._mmap[:128])
        self.total_size = self.data_offset + data_size

        meta_kv = self._read_rust_kv_section(self._mmap, meta_off) if meta_size > 0 else {}
        tok_kv = self._read_rust_kv_section(self._mmap, tok_off) if tok_size > 0 else {}
        all_kv = {**meta_kv, **tok_kv}

        arch_names = {
            1: "llama",
            2: "qwen2",
            3: "mistral",
            4: "mixtral",
            5: "deepseek2",
            6: "gemma2",
            7: "phi3",
            8: "qwen2moe",
        }
        def _as_int(val: Any, default: int) -> int:
            if isinstance(val, list):
                for x in val:
                    if isinstance(x, (int, float)) and x > 0:
                        return int(x)
                return int(val[0]) if val else default
            if val is None:
                return default
            return int(val)

        arch = str(all_kv.get("general.architecture") or arch_names.get(arch_id, "llama"))
        is_moe = bool(self.flags & 1) or n_experts > 0 or _as_int(all_kv.get(f"{arch}.expert_count"), 0) > 0
        exp_count = _as_int(all_kv.get(f"{arch}.expert_count"), n_experts)
        exp_used = _as_int(all_kv.get(f"{arch}.expert_used_count"), n_experts_used or 2)
        exp_shared = _as_int(all_kv.get(f"{arch}.expert_shared_count"), n_shared_experts)
        tokens_list = tok_kv.get("tokenizer.ggml.tokens", [])
        inferred_vocab = len(tokens_list) if isinstance(tokens_list, list) and tokens_list else vocab_size

        n_heads = _as_int(all_kv.get(f"{arch}.attention.head_count"), 16)
        n_kv_heads = _as_int(all_kv.get(f"{arch}.attention.head_count_kv"), 4)
        hidden_size = _as_int(all_kv.get(f"{arch}.embedding_length"), 2048)
        head_dim = _as_int(all_kv.get(f"{arch}.attention.key_length"), hidden_size // max(1, n_heads))

        self.config = FireWebConfig(
            model_type=arch,
            vocab_size=max(1, _as_int(all_kv.get(f"{arch}.vocab_size"), inferred_vocab)),
            hidden_size=hidden_size,
            intermediate_size=_as_int(all_kv.get(f"{arch}.feed_forward_length"), 5632),
            num_hidden_layers=max(1, _as_int(all_kv.get(f"{arch}.block_count"), n_layers)),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=_as_int(all_kv.get(f"{arch}.context_length"), 8192),
            rope_theta=float(all_kv.get(f"{arch}.rope.freq_base", 10000.0)),
            rms_norm_eps=float(all_kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
            bos_token_id=_as_int(tok_kv.get("tokenizer.ggml.bos_token_id"), 1),
            eos_token_id=_as_int(tok_kv.get("tokenizer.ggml.eos_token_id"), 2),
            pad_token_id=_as_int(tok_kv.get("tokenizer.ggml.padding_token_id"), _as_int(tok_kv.get("tokenizer.ggml.eos_token_id"), 2)),
            chat_template=tok_kv.get("tokenizer.chat_template"),
            moe=MoEConfig(
                num_experts=exp_count,
                num_experts_per_tok=max(1, exp_used),
                num_shared_experts=exp_shared,
                expert_intermediate_size=_as_int(all_kv.get(f"{arch}.expert_feed_forward_length"), 0),
            )
            if is_moe
            else None,
            extra=all_kv,
        )
        self.tokenizer_data = {
            "tokens": tokens_list if isinstance(tokens_list, list) else [],
            "scores": tok_kv.get("tokenizer.ggml.scores", []),
            "token_type": tok_kv.get("tokenizer.ggml.token_type", []),
            "merges": tok_kv.get("tokenizer.ggml.merges", []),
            "model": tok_kv.get("tokenizer.ggml.model", ""),
            "bos_token_id": self.config.bos_token_id,
            "eos_token_id": self.config.eos_token_id,
            "pad_token_id": self.config.pad_token_id,
            "chat_template": self.config.chat_template,
        }
        self._meta = {"format": "fwb1-rust", "arch": arch, "kv": meta_kv}
        self.tensors = {}
        name_pool_len_off = tensor_idx_off + tensor_count * 96
        (name_pool_len,) = struct.unpack_from("<I", self._mmap, name_pool_len_off)
        name_pool_off = name_pool_len_off + 4
        name_pool = self._mmap[name_pool_off : name_pool_off + name_pool_len]
        for i in range(tensor_count):
            off = tensor_idx_off + i * 96
            rec = self._mmap[off : off + 96]
            name_off, name_len, ggml_type, n_dims = struct.unpack("<IIII", rec[:16])
            dims = list(struct.unpack("<4Q", rec[16:48]))[:n_dims]
            t_off, byte_size = struct.unpack("<QQ", rec[64:80])
            name = bytes(name_pool[name_off : name_off + name_len]).decode("utf-8", errors="replace")
            dtype_name = GGML_TYPES.get(ggml_type, ("UNKNOWN", 1, 2))[0]
            self.tensors[name] = TensorInfo(
                name=name,
                dtype=ggml_type,
                dtype_name=dtype_name,
                shape=dims,
                offset=t_off,
                nbytes=byte_size,
            )

    def get_tensor_view(self, name: str) -> memoryview:
        """Return a zero-copy memoryview slice into the mmap for the named tensor."""
        info = self.tensors[name]
        return memoryview(self._mmap)[info.offset : info.offset + info.nbytes]

    def close(self) -> None:
        if getattr(self, "_mmap", None) is not None:
            self._mmap.close()
            self._mmap = None  # type: ignore[assignment]
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None  # type: ignore[assignment]

    def __enter__(self) -> FWBReader:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class FireWebMaster:
    """Orchestrates `.fwb` loading, `.gguf -> .fwb` auto-conversion, and HF Hub resolution."""

    DEFAULT_CACHE_DIR = Path.home() / ".cache" / "fireweb" / "fwb"

    @classmethod
    def find_external_converter(cls) -> str | None:
        """Locate an external FireWebMaster binary (Rust `fireweb-master`) if built or on PATH."""
        repo_root = Path(__file__).resolve().parents[2]
        local_candidates = [
            repo_root / "target" / "release" / "fireweb-master.exe",
            repo_root / "target" / "release" / "fireweb-master",
            repo_root / "target" / "debug" / "fireweb-master.exe",
        ]
        for lc in local_candidates:
            if lc.is_file():
                return str(lc)
        for candidate in ("fireweb-master", "FireWebMaster", "firewebmaster"):
            found = shutil.which(candidate)
            if found:
                return found
        return None

    @classmethod
    def convert(
        cls,
        gguf_path: str | Path,
        fwb_path: str | Path | None = None,
        *,
        backend: str = "auto",
        offload: OffloadConfig | None = None,
    ) -> Path:
        """Convert a `.gguf` model into a page-aligned `.fwb` file without loading it all into RAM."""
        src = Path(gguf_path)
        if not src.exists():
            raise FileNotFoundError(f"GGUF file not found: {src}")

        dst = Path(fwb_path) if fwb_path else src.with_suffix(".fwb")
        dst.parent.mkdir(parents=True, exist_ok=True)

        if backend in ("auto", "external"):
            ext = cls.find_external_converter()
            if ext is not None:
                res = subprocess.run([ext, "convert", str(src), str(dst), "--crc32"], capture_output=True, text=True)
                if res.returncode == 0 and dst.exists():
                    return dst
                if backend == "external":
                    raise RuntimeError(f"External FireWebMaster failed: {res.stderr}")

        gguf = GGUFReader(src)
        config = gguf.extract_config()
        if offload is not None:
            config.offload = offload
        tok_data = gguf.extract_tokenizer_data()
        writer = FWBWriter(
            dst,
            config=config,
            tokenizer_data=tok_data,
            source_info={"format": "gguf", "gguf_version": gguf.version, "filename": src.name},
        )
        return writer.write_from_gguf(gguf)

    @classmethod
    def _cached_fwb_path(cls, gguf_path: Path, cache_dir: Path | None = None) -> Path:
        base = cache_dir or cls.DEFAULT_CACHE_DIR
        base.mkdir(parents=True, exist_ok=True)
        stat = gguf_path.stat()
        key = hashlib.sha256(f"{gguf_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:12]
        return base / f"{gguf_path.stem}-{key}.fwb"

    @classmethod
    def resolve(
        cls,
        model_id_or_path: str | Path,
        *,
        filename: str | None = None,
        cache_dir: str | Path | None = None,
        force_convert: bool = False,
        offload: OffloadConfig | None = None,
    ) -> ResolvedModel:
        """Resolve a `.fwb`, `.gguf`, local directory, or HF repo ID to a ready-to-mmap `.fwb`."""
        raw = str(model_id_or_path)
        p = Path(raw)
        cdir = Path(cache_dir) if cache_dir else None

        # 1. Direct .fwb file
        if p.is_file() and p.suffix.lower() == ".fwb":
            with FWBReader(p) as reader:
                cfg = reader.config
                if offload is not None:
                    cfg.offload = offload
                return ResolvedModel(
                    fwb_path=p,
                    config=cfg,
                    tokenizer_data=reader.tokenizer_data,
                    source_path=str(p),
                    converted_from_gguf=False,
                )

        # 2. Direct .gguf file -> auto-convert via FireWebMaster
        if p.is_file() and p.suffix.lower() == ".gguf":
            target_fwb = cls._cached_fwb_path(p, cdir)
            if force_convert or not target_fwb.exists():
                cls.convert(p, target_fwb, offload=offload)
            with FWBReader(target_fwb) as reader:
                return ResolvedModel(
                    fwb_path=target_fwb,
                    config=reader.config,
                    tokenizer_data=reader.tokenizer_data,
                    source_path=str(p),
                    converted_from_gguf=True,
                )

        # 3. Local directory containing .fwb or .gguf
        if p.is_dir():
            fwb_files = sorted(p.glob("*.fwb"))
            if fwb_files:
                return cls.resolve(fwb_files[0], cache_dir=cdir, offload=offload)
            gguf_files = sorted(p.glob("*.gguf"))
            if gguf_files:
                chosen = next((g for g in gguf_files if filename and g.name == filename), gguf_files[0])
                return cls.resolve(chosen, cache_dir=cdir, force_convert=force_convert, offload=offload)

        # 4. HuggingFace Hub repo ID (e.g. "bloomer010/Ling-3.0-tiny-GGUF" or "repo:file.gguf")
        if "/" in raw and not p.exists():
            repo_id = raw
            if ":" in raw:
                repo_id, filename = raw.split(":", 1)
            local_model = cls._download_from_hf(repo_id, filename=filename, cache_dir=cdir)
            return cls.resolve(local_model, cache_dir=cdir, force_convert=force_convert, offload=offload)

        raise FileNotFoundError(f"Could not resolve FireWeb model from: {model_id_or_path}")

    @classmethod
    def _download_from_hf(
        cls,
        repo_id: str,
        *,
        filename: str | None = None,
        cache_dir: Path | None = None,
    ) -> Path:
        try:
            from huggingface_hub import HfApi, hf_hub_download
        except ImportError as exc:
            raise ImportError(
                f"huggingface_hub is required to download '{repo_id}'. Install with: pip install huggingface_hub"
            ) from exc

        if filename is None:
            files = HfApi().list_repo_files(repo_id)
            fwb = [f for f in files if f.endswith(".fwb")]
            gguf = [f for f in files if f.endswith(".gguf")]
            if fwb:
                filename = fwb[0]
            elif gguf:
                q4 = [f for f in gguf if "Q4_K_M" in f or "q4_k_m" in f]
                filename = q4[0] if q4 else gguf[0]
            else:
                raise FileNotFoundError(f"No .fwb or .gguf files found in HF repo '{repo_id}'")

        downloaded = hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=str(cache_dir) if cache_dir else None)
        return Path(downloaded)
