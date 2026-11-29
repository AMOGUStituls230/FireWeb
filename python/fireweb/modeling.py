"""HuggingFace transformers-compatible FireWebModel, streamers, and pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
import sys
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from .config import FireWebConfig, OffloadConfig
from .engine import ExecutionPlan, FireWebEngine, RuntimeStats
from .master import FWBReader, FireWebMaster
from .tokenizer import FireWebTokenizer


@dataclass
class GenerationConfig:
    """HuggingFace-compatible generation hyperparameters."""

    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    stop_strings: list[str] | None = None
    use_cache: bool = True
    seed: int | None = None

    @classmethod
    def from_kwargs(cls, base: GenerationConfig | None = None, **kwargs: Any) -> GenerationConfig:
        cfg = GenerationConfig(**(base.__dict__ if base is not None else {}))
        for k, v in kwargs.items():
            if hasattr(cfg, k) and v is not None:
                setattr(cfg, k, v)
        return cfg


@dataclass
class GenerateOutput:
    """Structured output returned when `return_dict_in_generate=True`."""

    sequences: Any
    stats: list[RuntimeStats] = field(default_factory=list)


class TextStreamer:
    """Streams generated tokens to stdout (or a custom callback) as they are decoded."""

    def __init__(
        self,
        tokenizer: FireWebTokenizer,
        skip_prompt: bool = True,
        skip_special_tokens: bool = True,
        on_text: Callable[[str], None] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.skip_prompt = skip_prompt
        self.skip_special_tokens = skip_special_tokens
        self.on_text = on_text
        self._prompt_seen = False
        self._token_cache: list[int] = []
        self._printed_len = 0

    def put(self, value: Any) -> None:
        ids = _flatten_first_seq(value)
        if not self._prompt_seen and self.skip_prompt:
            self._prompt_seen = True
            return
        self._token_cache.extend(ids)
        text = self.tokenizer.decode(self._token_cache, skip_special_tokens=self.skip_special_tokens)
        delta = text[self._printed_len :]
        if delta:
            self._printed_len = len(text)
            self.on_finalized_text(delta, stream_end=False)

    def end(self) -> None:
        self.on_finalized_text("", stream_end=True)

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        if self.on_text is not None:
            if text:
                self.on_text(text)
        else:
            sys.stdout.write(text + ("\n" if stream_end else ""))
            sys.stdout.flush()


class TextIteratorStreamer(TextStreamer):
    """Thread-safe queue-backed streamer matching `transformers.TextIteratorStreamer`."""

    def __init__(
        self,
        tokenizer: FireWebTokenizer,
        skip_prompt: bool = True,
        skip_special_tokens: bool = True,
        timeout: float | None = None,
    ) -> None:
        super().__init__(tokenizer, skip_prompt=skip_prompt, skip_special_tokens=skip_special_tokens)
        self.timeout = timeout
        self._queue: Queue[str | None] = Queue()

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        if text:
            self._queue.put(text)
        if stream_end:
            self._queue.put(None)

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        try:
            item = self._queue.get(timeout=self.timeout)
        except Empty as exc:
            raise TimeoutError("TextIteratorStreamer timed out waiting for next token") from exc
        if item is None:
            raise StopIteration
        return item


def _flatten_first_seq(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        return [int(x) for x in value[0]]
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    return [int(value)]


def _normalize_batch_input(input_ids: Any) -> tuple[list[list[int]], str]:
    """Return `(batch_of_id_lists, original_type_tag)`."""
    if input_ids is None:
        return [[1]], "list"
    kind = "list"
    try:
        import torch

        if isinstance(input_ids, torch.Tensor):
            kind = "pt"
            arr = input_ids.detach().cpu().tolist()
            return (arr if arr and isinstance(arr[0], list) else [arr]), kind
    except ImportError:
        pass
    if isinstance(input_ids, np.ndarray):
        kind = "np"
        arr = input_ids.tolist()
        return (arr if arr and isinstance(arr[0], list) else [arr]), kind
    if isinstance(input_ids, Sequence) and input_ids and isinstance(input_ids[0], Sequence):
        return [[int(x) for x in row] for row in input_ids], kind
    return [[int(x) for x in input_ids]], kind


def _pack_sequences(sequences: list[list[int]], kind: str, pad_id: int) -> Any:
    max_len = max(len(s) for s in sequences)
    padded = [s + [pad_id] * (max_len - len(s)) for s in sequences]
    if kind == "pt":
        import torch

        return torch.tensor(padded, dtype=torch.long)
    if kind == "np":
        return np.array(padded, dtype=np.int64)
    return padded


class FireWebModel:
    """HuggingFace `PreTrainedModel`-like causal LM backed by `.fwb` zero-copy mmap."""

    def __init__(self, config: FireWebConfig, engine: FireWebEngine, fwb_path: Path) -> None:
        self.config = config
        self.engine = engine
        self.fwb_path = fwb_path
        self.generation_config = GenerationConfig(
            eos_token_id=config.eos_token_id,
            pad_token_id=config.pad_token_id,
        )

    @property
    def execution_plan(self) -> ExecutionPlan:
        return self.engine.plan

    def memory_summary(self) -> str:
        return self.engine.plan.summary()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        vram_budget_gb: float | None = None,
        ram_budget_gb: float | None = None,
        kv_cache_dtype: str = "q8_0",
        moe_expert_cache_slots: int = 32,
        cache_dir: str | Path | None = None,
        filename: str | None = None,
        force_convert: bool = False,
        **_: Any,
    ) -> FireWebModel:
        """Load a `.fwb`, `.gguf` (auto-converted via FireWebMaster), or HF Hub model."""
        offload = OffloadConfig(
            device_map=device_map,
            vram_budget_gb=vram_budget_gb,
            ram_budget_gb=ram_budget_gb,
            moe_expert_cache_slots=moe_expert_cache_slots,
        )
        resolved = FireWebMaster.resolve(
            pretrained_model_name_or_path,
            filename=filename,
            cache_dir=cache_dir,
            force_convert=force_convert,
            offload=offload,
        )
        resolved.config.quantization.kv_cache_dtype = kv_cache_dtype
        reader = FWBReader(resolved.fwb_path)
        engine = FireWebEngine(reader, resolved.config)
        return cls(config=resolved.config, engine=engine, fwb_path=resolved.fwb_path)

    def generate(
        self,
        input_ids: Any = None,
        attention_mask: Any = None,
        generation_config: GenerationConfig | None = None,
        streamer: TextStreamer | None = None,
        return_dict_in_generate: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Generate token sequences with HuggingFace `transformers.generate()` ergonomics."""
        del attention_mask
        cfg = GenerationConfig.from_kwargs(generation_config or self.generation_config, **kwargs)
        batch, kind = _normalize_batch_input(input_ids)
        eos_id = cfg.eos_token_id if cfg.eos_token_id is not None else self.config.eos_token_id
        pad_id = cfg.pad_token_id if cfg.pad_token_id is not None else (eos_id or 0)

        out_sequences: list[list[int]] = []
        all_stats: list[RuntimeStats] = []

        for b_idx, prompt in enumerate(batch):
            if streamer is not None and b_idx == 0:
                streamer.put(prompt)

            generated: list[int] = []
            last_stats = RuntimeStats()
            decoded_so_far = ""
            for tok_id, stats in self.engine.generate_stream(
                prompt,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                top_k=cfg.top_k,
                repetition_penalty=cfg.repetition_penalty,
                do_sample=cfg.do_sample,
                eos_token_id=eos_id,
                seed=cfg.seed,
            ):
                generated.append(tok_id)
                last_stats = stats
                if streamer is not None and b_idx == 0:
                    streamer.put([tok_id])
                    if cfg.stop_strings:
                        decoded_so_far = streamer.tokenizer.decode(generated, skip_special_tokens=True)
                        if any(s in decoded_so_far for s in cfg.stop_strings):
                            break

            out_sequences.append(prompt + generated)
            all_stats.append(last_stats)

        if streamer is not None:
            streamer.end()

        packed = _pack_sequences(out_sequences, kind=kind, pad_id=pad_id)
        if return_dict_in_generate:
            return GenerateOutput(sequences=packed, stats=all_stats)
        return packed

    def stream_generate(
        self,
        input_ids: Any,
        tokenizer: FireWebTokenizer | None = None,
        **kwargs: Any,
    ) -> Iterator[str | int]:
        """Ergonomic Python generator yielding text deltas (if tokenizer given) or token IDs."""
        cfg = GenerationConfig.from_kwargs(self.generation_config, **kwargs)
        batch, _ = _normalize_batch_input(input_ids)
        prompt = batch[0]
        eos_id = cfg.eos_token_id if cfg.eos_token_id is not None else self.config.eos_token_id

        acc: list[int] = []
        printed_len = 0
        for tok_id, _ in self.engine.generate_stream(
            prompt,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            repetition_penalty=cfg.repetition_penalty,
            do_sample=cfg.do_sample,
            eos_token_id=eos_id,
            seed=cfg.seed,
        ):
            if tokenizer is None:
                yield tok_id
            else:
                acc.append(tok_id)
                full = tokenizer.decode(acc, skip_special_tokens=True)
                delta = full[printed_len:]
                if delta:
                    printed_len = len(full)
                    if cfg.stop_strings and any(s in full for s in cfg.stop_strings):
                        break
                    yield delta

    def chat(
        self,
        tokenizer: FireWebTokenizer,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> str:
        """One-liner chat helper using `apply_chat_template` + `generate()`."""
        prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        out = self.generate(prompt_ids, **kwargs)
        prompt_len = len(prompt_ids[0]) if isinstance(prompt_ids[0], list) else len(prompt_ids)
        return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> FireWebModel:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


AutoModelForCausalLM = FireWebModel


class TextGenerationPipeline:
    """`transformers.pipeline('text-generation', ...)` compatible callable."""

    def __init__(self, model: FireWebModel, tokenizer: FireWebTokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer

    def __call__(self, prompt: str | list[str], **kwargs: Any) -> list[dict[str, str]]:
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        results: list[dict[str, str]] = []
        for p in prompts:
            enc = self.tokenizer(p)
            out = self.model.generate(enc["input_ids"], **kwargs)
            text = self.tokenizer.decode(out[0], skip_special_tokens=True)
            results.append({"generated_text": text})
        return results


def pipeline(
    task: str,
    model: str | Path | FireWebModel,
    tokenizer: str | Path | FireWebTokenizer | None = None,
    **kwargs: Any,
) -> TextGenerationPipeline:
    """Create a HuggingFace-compatible FireWeb pipeline."""
    if task != "text-generation":
        raise ValueError(f"Unsupported FireWeb pipeline task: {task!r} (expected 'text-generation')")
    fw_model = model if isinstance(model, FireWebModel) else FireWebModel.from_pretrained(model, **kwargs)
    if isinstance(tokenizer, FireWebTokenizer):
        fw_tok = tokenizer
    elif tokenizer is not None:
        fw_tok = FireWebTokenizer.from_pretrained(tokenizer)
    else:
        fw_tok = FireWebTokenizer.from_pretrained(fw_model.fwb_path)
    return TextGenerationPipeline(fw_model, fw_tok)
