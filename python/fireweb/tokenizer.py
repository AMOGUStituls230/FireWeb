"""AutoTokenizer-compatible tokenizer interface for FireWeb (.fwb / .gguf / HF)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


class BatchEncoding(dict):
    """HuggingFace-compatible dictionary of tokenized outputs with `.to(device)`."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def to(self, device: Any) -> BatchEncoding:
        try:
            import torch
        except ImportError:
            return self
        moved = BatchEncoding()
        for k, v in self.items():
            moved[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        return moved


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_GPT2_B2U = _gpt2_bytes_to_unicode()
_GPT2_U2B = {v: k for k, v in _GPT2_B2U.items()}


class FireWebTokenizer:
    """Ergonomic, AutoTokenizer-compatible tokenizer backed by .fwb/.gguf vocab or HF fallback."""

    def __init__(
        self,
        vocab: Sequence[str] | None = None,
        *,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int | None = None,
        unk_token_id: int = 0,
        chat_template: str | None = None,
        merges: Sequence[str] | None = None,
        token_type: Sequence[int] | None = None,
        model_type: str = "",
        hf_tokenizer: Any = None,
    ) -> None:
        self._hf = hf_tokenizer
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id if pad_token_id is not None else eos_token_id
        self.unk_token_id = unk_token_id
        self.chat_template = chat_template
        self.model_type = model_type
        self._bpe_ranks: dict[tuple[str, str], int] = {}
        self._special_tokens: dict[str, int] = {}
        self._special_re: Any = None

        if vocab:
            self.id_to_token: list[str] = list(vocab)
            self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}
            if merges:
                for rank, m in enumerate(merges):
                    parts = m.split(" ", 1) if isinstance(m, str) else []
                    if len(parts) == 2:
                        self._bpe_ranks[(parts[0], parts[1])] = rank
            # Collect special/control tokens (type == 3 or <|...|> / <role>...)
            if token_type and len(token_type) == len(self.id_to_token):
                for idx, (tok, tt) in enumerate(zip(self.id_to_token, token_type)):
                    if tt == 3 and tok:
                        self._special_tokens[tok] = idx
            for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<role>", "<|role_end|>", "<|endoftext|>"):
                if tok in self.token_to_id:
                    self._special_tokens[tok] = self.token_to_id[tok]
            if self._special_tokens:
                import re

                escaped = sorted((re.escape(k) for k in self._special_tokens), key=len, reverse=True)
                self._special_re = re.compile("(" + "|".join(escaped) + ")")
        else:
            # Byte-level fallback vocabulary (0..255 + special tokens) so standalone tests always work
            specials = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"]
            self.id_to_token = specials + [chr(i) if 32 <= i < 127 else f"<0x{i:02X}>" for i in range(256)]
            self.token_to_id = {tok: idx for idx, tok in enumerate(self.id_to_token)}
            self.bos_token_id = 1
            self.eos_token_id = 2
            self.pad_token_id = 2

    @property
    def vocab_size(self) -> int:
        if self._hf is not None:
            return int(len(self._hf))
        return len(self.id_to_token)

    @property
    def eos_token(self) -> str:
        if self._hf is not None:
            return str(self._hf.eos_token)
        return self.id_to_token[self.eos_token_id] if 0 <= self.eos_token_id < len(self.id_to_token) else "</s>"

    @property
    def bos_token(self) -> str:
        if self._hf is not None:
            return str(self._hf.bos_token)
        return self.id_to_token[self.bos_token_id] if 0 <= self.bos_token_id < len(self.id_to_token) else "<s>"

    def _bpe(self, token: str) -> list[str]:
        if len(token) <= 1:
            return [token]
        word = list(token)
        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best_pair = min(pairs, key=lambda p: self._bpe_ranks.get(p, 10**12))
            if best_pair not in self._bpe_ranks:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if self._hf is not None:
            return list(self._hf.encode(text, add_special_tokens=add_special_tokens))

        if self._bpe_ranks:
            import re

            chunks = self._special_re.split(text) if self._special_re is not None else [text]
            ids: list[int] = []
            gpt2_pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-zÀ-ÖØ-öø-ÿА-Яа-яЁё]+| ?[0-9]| ?[^\sA-Za-z0-9А-Яа-яЁё]+|\s+(?!\S)|\s+""")
            for chunk in chunks:
                if not chunk:
                    continue
                if chunk in self._special_tokens:
                    ids.append(self._special_tokens[chunk])
                    continue
                for word in gpt2_pat.findall(chunk):
                    encoded_word = "".join(_GPT2_B2U[b] for b in word.encode("utf-8"))
                    for bpe_tok in self._bpe(encoded_word):
                        if bpe_tok in self.token_to_id:
                            ids.append(self.token_to_id[bpe_tok])
                        else:
                            for ch in bpe_tok:
                                ids.append(self.token_to_id.get(ch, self.unk_token_id))
            return ids

        ids = [self.bos_token_id] if add_special_tokens and self.bos_token_id is not None else []
        # Greedy longest-match over vocab, falling back to UTF-8 byte tokens
        i = 0
        n = len(text)
        max_tok_len = 16
        while i < n:
            matched = None
            for end in range(min(n, i + max_tok_len), i, -1):
                sub = text[i:end]
                if sub in self.token_to_id:
                    matched = self.token_to_id[sub]
                    i = end
                    break
                sp_sub = "▁" + sub
                if sp_sub in self.token_to_id:
                    matched = self.token_to_id[sp_sub]
                    i = end
                    break
            if matched is not None:
                ids.append(matched)
            else:
                for b in text[i].encode("utf-8"):
                    byte_tok = f"<0x{b:02X}>"
                    ids.append(self.token_to_id.get(byte_tok, self.unk_token_id))
                i += 1
        return ids

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        ids = [int(t) for t in token_ids]
        if self._hf is not None:
            return str(self._hf.decode(ids, skip_special_tokens=skip_special_tokens))

        specials = {self.bos_token_id, self.eos_token_id, self.pad_token_id, self.unk_token_id}
        out_parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if skip_special_tokens and (tid in specials or (0 <= tid < len(self.id_to_token) and self.id_to_token[tid] in self._special_tokens)):
                continue
            if 0 <= tid < len(self.id_to_token):
                tok = self.id_to_token[tid]
                if tok.startswith("<0x") and tok.endswith(">") and len(tok) == 6:
                    byte_buf.append(int(tok[3:5], 16))
                elif self._bpe_ranks:
                    for ch in tok:
                        if ch in _GPT2_U2B:
                            byte_buf.append(_GPT2_U2B[ch])
                        else:
                            flush_bytes()
                            out_parts.append(ch)
                else:
                    flush_bytes()
                    out_parts.append(tok.replace("▁", " ").replace("Ġ", " "))
        flush_bytes()
        return "".join(out_parts)

    def batch_decode(self, sequences: Sequence[Sequence[int]], skip_special_tokens: bool = True) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        return_tensors: str | None = None,
        enable_thinking: bool = False,
    ) -> str | list[int] | Any:
        if self._hf is not None and getattr(self._hf, "chat_template", None):
            try:
                return self._hf.apply_chat_template(
                    conversation,
                    tokenize=tokenize,
                    add_generation_prompt=add_generation_prompt,
                    return_tensors=return_tensors,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                return self._hf.apply_chat_template(
                    conversation,
                    tokenize=tokenize,
                    add_generation_prompt=add_generation_prompt,
                    return_tensors=return_tensors,
                )

        if self.chat_template and "<role>HUMAN</role>" in self.chat_template:
            parts: list[str] = []
            for msg in conversation:
                role = msg.get("role", "user").lower()
                content = msg.get("content", "")
                if role == "system":
                    parts.append(f"<role>SYSTEM</role>{content}<|role_end|>")
                elif role == "assistant":
                    parts.append(f"<role>ASSISTANT</role>\n<think></think>{content}<|role_end|>")
                else:
                    parts.append(f"<role>HUMAN</role>{content}<|role_end|>")
            if add_generation_prompt:
                parts.append("<role>ASSISTANT</role>" + ("\n<think>" if enable_thinking else "\n<think></think>"))
            rendered = "".join(parts)
        else:
            # Clean ChatML default (compatible with Qwen3 and modern GGUF models)
            parts = []
            for msg in conversation:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            if add_generation_prompt:
                if not enable_thinking:
                    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                else:
                    parts.append("<|im_start|>assistant\n")
            rendered = "".join(parts)

        if not tokenize:
            return rendered
        ids = self.encode(rendered, add_special_tokens=False)
        if return_tensors == "pt":
            import torch

            return torch.tensor([ids], dtype=torch.long)
        if return_tensors == "np":
            return np.array([ids], dtype=np.int64)
        return ids

    def __call__(
        self,
        text: str | list[str],
        *,
        padding: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
    ) -> BatchEncoding:
        if self._hf is not None:
            res = self._hf(
                text,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                return_tensors=return_tensors,
                add_special_tokens=add_special_tokens,
            )
            return BatchEncoding(res)

        is_single = isinstance(text, str)
        texts = [text] if is_single else list(text)
        encoded = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]

        if truncation and max_length is not None:
            encoded = [seq[:max_length] for seq in encoded]

        if padding and len(encoded) > 1:
            target_len = max(len(seq) for seq in encoded)
            masks = [[1] * len(seq) + [0] * (target_len - len(seq)) for seq in encoded]
            encoded = [seq + [self.pad_token_id] * (target_len - len(seq)) for seq in encoded]
        else:
            masks = [[1] * len(seq) for seq in encoded]

        if return_tensors == "pt":
            import torch

            return BatchEncoding(
                {
                    "input_ids": torch.tensor(encoded, dtype=torch.long),
                    "attention_mask": torch.tensor(masks, dtype=torch.long),
                }
            )
        if return_tensors == "np":
            return BatchEncoding(
                {
                    "input_ids": np.array(encoded, dtype=np.int64),
                    "attention_mask": np.array(masks, dtype=np.int64),
                }
            )
        if is_single:
            return BatchEncoding({"input_ids": encoded[0], "attention_mask": masks[0]})
        return BatchEncoding({"input_ids": encoded, "attention_mask": masks})

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs: Any) -> FireWebTokenizer:
        """Load tokenizer from `.fwb`, `.gguf`, local directory, or HuggingFace Hub."""
        from .master import FireWebMaster, FWBReader, GGUFReader

        p = Path(str(pretrained_model_name_or_path))
        if p.is_file() and p.suffix.lower() == ".fwb":
            with FWBReader(p) as r:
                td = r.tokenizer_data
            return cls(
                vocab=td.get("tokens"),
                bos_token_id=int(td.get("bos_token_id", 1)),
                eos_token_id=int(td.get("eos_token_id", 2)),
                pad_token_id=td.get("pad_token_id"),
                unk_token_id=int(td.get("unk_token_id", 0)),
                chat_template=td.get("chat_template"),
                merges=td.get("merges"),
                token_type=td.get("token_type"),
                model_type=str(td.get("model", "")),
            )

        if p.is_file() and p.suffix.lower() == ".gguf":
            td = GGUFReader(p).extract_tokenizer_data()
            return cls(
                vocab=td.get("tokens"),
                bos_token_id=int(td.get("bos_token_id", 1)),
                eos_token_id=int(td.get("eos_token_id", 2)),
                pad_token_id=td.get("pad_token_id"),
                unk_token_id=int(td.get("unk_token_id", 0)),
                chat_template=td.get("chat_template"),
                merges=td.get("merges"),
                token_type=td.get("token_type"),
                model_type=str(td.get("model", "")),
            )

        if p.is_dir() and (p / "tokenizer.json").exists():
            try:
                from transformers import AutoTokenizer as HFAutoTokenizer

                return cls(hf_tokenizer=HFAutoTokenizer.from_pretrained(str(p), **kwargs))
            except Exception:
                data = json.loads((p / "tokenizer.json").read_text(encoding="utf-8"))
                vocab = list((data.get("model", {}).get("vocab") or {}).keys())
                return cls(vocab=vocab or None)

        # Fallback to FireWebMaster resolution (e.g. HF GGUF repo)
        resolved = FireWebMaster.resolve(pretrained_model_name_or_path)
        td = resolved.tokenizer_data
        return cls(
            vocab=td.get("tokens"),
            bos_token_id=int(td.get("bos_token_id", 1)),
            eos_token_id=int(td.get("eos_token_id", 2)),
            pad_token_id=td.get("pad_token_id"),
            unk_token_id=int(td.get("unk_token_id", 0)),
            chat_template=td.get("chat_template"),
        )


AutoTokenizer = FireWebTokenizer
