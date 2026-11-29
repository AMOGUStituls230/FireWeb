"""Configuration dataclasses for FireWeb dense & MoE models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class QuantizationConfig:
    """Quantization parameters for weights and KV cache."""

    bits: int = 4
    quant_type: str = "Q4_K_M"
    group_size: int = 32
    kv_cache_dtype: str = "q8_0"  # "fp16", "q8_0", "q4_0"

    @property
    def bytes_per_weight(self) -> float:
        """Approximate average bytes per parameter including scales."""
        table = {
            "F32": 4.0,
            "F16": 2.0,
            "BF16": 2.0,
            "Q8_0": 1.0625,
            "Q6_K": 0.8203,
            "Q5_K_M": 0.6875,
            "Q4_K_M": 0.5625,
            "Q4_0": 0.5625,
        }
        return table.get(self.quant_type.upper(), max(0.5, self.bits / 8.0))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantizationConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class OffloadConfig:
    """Hybrid VRAM + RAM + NVMe offload budget configuration."""

    device_map: str = "auto"
    vram_budget_gb: float | None = None
    ram_budget_gb: float | None = None
    pin_embeddings: bool = True
    pin_attention: bool = True
    pin_kv_cache: bool = True
    pin_shared_experts: bool = True
    async_prefetch: bool = True
    moe_expert_cache_slots: int = 32

    def resolve_budgets(self) -> tuple[float, float]:
        """Return (vram_gb, ram_gb) using detected hardware if not explicitly set."""
        vram = self.vram_budget_gb
        ram = self.ram_budget_gb

        if vram is None:
            vram = _detect_vram_gb() * 0.90  # Reserve 10% for CUDA context & activations
        if ram is None:
            ram = _detect_ram_gb() * 0.85

        return max(0.5, round(vram, 2)), max(1.0, round(ram, 2))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OffloadConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def _detect_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.total_memory / (1024**3)
    except Exception:
        pass
    return 8.0


def _detect_ram_gb() -> float:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullTotalPhys / (1024**3)
    except Exception:
        pass
    return 16.0


@dataclass
class MoEConfig:
    """Mixture-of-Experts routing and expert layout configuration."""

    num_experts: int = 0
    num_experts_per_tok: int = 2
    num_shared_experts: int = 0
    expert_intermediate_size: int = 0
    norm_topk_prob: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MoEConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class FireWebConfig:
    """HuggingFace PretrainedConfig-compatible model configuration."""

    architectures: list[str] = field(default_factory=lambda: ["LlamaForCausalLM"])
    model_type: str = "llama"
    vocab_size: int = 32000
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int | None = None
    max_position_embeddings: int = 8192
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int | None = None
    chat_template: str | None = None
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    offload: OffloadConfig = field(default_factory=OffloadConfig)
    moe: MoEConfig | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // max(1, self.num_attention_heads)
        if self.pad_token_id is None:
            self.pad_token_id = self.eos_token_id

    @property
    def is_moe(self) -> bool:
        return self.moe is not None and self.moe.num_experts > 0

    def estimate_weights_gb(self) -> float:
        """Estimate total weight size in GB for dense or MoE models."""
        bpw = self.quantization.bytes_per_weight
        h = self.hidden_size
        head_dim = self.head_dim or (h // max(1, self.num_attention_heads))
        kv_dim = self.num_key_value_heads * head_dim

        # Attention projections per layer: Q + K + V + O
        attn_params = h * (self.num_attention_heads * head_dim + 2 * kv_dim + h)

        if self.is_moe and self.moe is not None:
            exp_inter = self.moe.expert_intermediate_size or self.intermediate_size
            # Gate + SwiGLU (gate, up, down) per routed + shared expert
            expert_params = 3 * h * exp_inter
            routed = self.moe.num_experts * expert_params
            shared = self.moe.num_shared_experts * expert_params
            router = h * self.moe.num_experts
            ffn_params = routed + shared + router
        else:
            ffn_params = 3 * h * self.intermediate_size

        per_layer = attn_params + ffn_params + 2 * h
        embed_params = self.vocab_size * h * (1 if self.tie_word_embeddings else 2)
        total_params = embed_params + self.num_hidden_layers * per_layer
        return (total_params * bpw) / (1024**3)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data

    def save_pretrained(self, save_directory: str | Path) -> Path:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "config.json"
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FireWebConfig:
        d = dict(data)
        quant = QuantizationConfig.from_dict(d.pop("quantization", {}) or {})
        offload = OffloadConfig.from_dict(d.pop("offload", {}) or {})
        moe_raw = d.pop("moe", None)
        moe = MoEConfig.from_dict(moe_raw) if isinstance(moe_raw, dict) and moe_raw.get("num_experts", 0) > 0 else None
        extra_raw = d.pop("extra", {}) or {}
        known = {k: d.pop(k) for k in list(d.keys()) if k in cls.__dataclass_fields__}
        return cls(quantization=quant, offload=offload, moe=moe, extra={**extra_raw, **d}, **known)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path) -> FireWebConfig:
        path = Path(pretrained_model_name_or_path)
        if path.is_dir():
            cfg_file = path / "config.json"
            if cfg_file.exists():
                return cls.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))
        raise FileNotFoundError(f"No config.json found at {pretrained_model_name_or_path}")
