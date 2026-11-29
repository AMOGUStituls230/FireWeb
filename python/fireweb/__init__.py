"""FireWeb: Transformers-compatible Python API for hybrid VRAM+RAM LLM inference."""

import importlib
from typing import Any

__version__ = "0.1.0"

_EXPORTS = {
    "config": ["FireWebConfig", "MoEConfig", "OffloadConfig", "QuantizationConfig"],
    "engine": ["create_cli_engine"],
    "master": ["FWBReader", "FWBWriter", "FireWebMaster", "ResolvedModel"],
    "modeling": ["AutoModelForCausalLM", "FireWebModel", "GenerateOutput",
                 "GenerationConfig", "TextIteratorStreamer", "TextStreamer", "pipeline"],
    "tokenizer": ["AutoTokenizer", "BatchEncoding", "FireWebTokenizer"],
}
_NAME_TO_MOD = {n: m for m, names in _EXPORTS.items() for n in names}

__all__ = [n for names in _EXPORTS.values() for n in names] + ["__version__"]


def __getattr__(name: str) -> Any:
    mod = _NAME_TO_MOD.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{mod}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)
