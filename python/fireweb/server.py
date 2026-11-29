"""OpenAI-compatible REST & SSE streaming server for FireWeb."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Iterator
import uuid

from pydantic import BaseModel, Field

from .modeling import FireWebModel
from .tokenizer import FireWebTokenizer


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "fireweb-local"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.7, ge=0.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0)
    stream: bool = False
    stop: str | list[str] | None = None


class CompletionRequest(BaseModel):
    model: str = "fireweb-local"
    prompt: str
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.7, ge=0.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    stream: bool = False
    stop: str | list[str] | None = None


def create_app(
    model: FireWebModel,
    tokenizer: FireWebTokenizer,
    model_name: str = "fireweb-local",
) -> Any:
    """Create a FastAPI application implementing OpenAI `/v1/*` endpoints."""
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    app = FastAPI(title="FireWeb OpenAI Server", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": model_name,
            "is_moe": model.config.is_moe,
            "memory_summary": model.memory_summary(),
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "fireweb",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> Any:
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        prompt_ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if isinstance(prompt_ids, list) and prompt_ids and isinstance(prompt_ids[0], list):
            prompt_ids = prompt_ids[0]
        stop_strings = [req.stop] if isinstance(req.stop, str) else req.stop
        comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            def event_stream() -> Iterator[str]:
                for delta in model.stream_generate(
                    prompt_ids,
                    tokenizer=tokenizer,
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    do_sample=req.temperature > 0.0,
                    stop_strings=stop_strings,
                ):
                    chunk = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                final_chunk = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        out = model.generate(
            prompt_ids,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            do_sample=req.temperature > 0.0,
            stop_strings=stop_strings,
        )
        gen_ids = out[0][len(prompt_ids) :]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {
            "id": comp_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
            },
        }

    @app.post("/v1/completions")
    def completions(req: CompletionRequest) -> Any:
        prompt_ids = tokenizer.encode(req.prompt, add_special_tokens=True)
        stop_strings = [req.stop] if isinstance(req.stop, str) else req.stop
        comp_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            def event_stream() -> Iterator[str]:
                for delta in model.stream_generate(
                    prompt_ids,
                    tokenizer=tokenizer,
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    do_sample=req.temperature > 0.0,
                    stop_strings=stop_strings,
                ):
                    chunk = {
                        "id": comp_id,
                        "object": "text_completion",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        out = model.generate(
            prompt_ids,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            do_sample=req.temperature > 0.0,
            stop_strings=stop_strings,
        )
        gen_ids = out[0][len(prompt_ids) :]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {
            "id": comp_id,
            "object": "text_completion",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
            },
        }

    return app


def serve(
    model_or_path: str,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    vram_budget_gb: float | None = None,
    ram_budget_gb: float | None = None,
) -> None:
    """Load a `.fwb` or `.gguf` model and launch the OpenAI-compatible HTTP server."""
    import uvicorn

    model = FireWebModel.from_pretrained(
        model_or_path,
        vram_budget_gb=vram_budget_gb,
        ram_budget_gb=ram_budget_gb,
    )
    tokenizer = FireWebTokenizer.from_pretrained(model.fwb_path)
    app = create_app(model, tokenizer, model_name=str(model_or_path))
    uvicorn.run(app, host=host, port=port)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch FireWeb OpenAI-compatible API server")
    parser.add_argument("--model", required=True, help="Path to .fwb, .gguf, or HF repo ID")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--vram-budget-gb", type=float, default=None)
    parser.add_argument("--ram-budget-gb", type=float, default=None)
    args = parser.parse_args()
    serve(
        args.model,
        host=args.host,
        port=args.port,
        vram_budget_gb=args.vram_budget_gb,
        ram_budget_gb=args.ram_budget_gb,
    )


if __name__ == "__main__":
    main()
