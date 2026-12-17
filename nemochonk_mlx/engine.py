"""Unified inference engine for NemoChonk MLX (DRY single source of truth).

Used by:
- CLI runner (`scripts/generate.py`)
- OpenAI + Anthropic/Claude Code API server (`nemochonk_mlx/server.py`)
- Local live dashboard (`dashboard/server.py`)

Features:
- Single dedicated MLX worker thread (eliminates Metal multi-thread deadlocks)
- `mx.async_eval` GPU/CPU pipelining + `mx.set_wired_limit`
- Clean sampling: temperature, top_p, min_p, stop sequences
- Tekken v15 special token parsing (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`)
- Instant cancellation on client disconnect or superseding request
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Literal, Optional

import mlx.core as mx
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, Tool
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from .loader import load_model

# Tekken v15 control token IDs (verified from reference/tekken.json)
TOOL_CALLS_TOKEN_ID = 9    # [TOOL_CALLS]
THINK_START_TOKEN_ID = 34  # [THINK]
THINK_END_TOKEN_ID = 35    # [/THINK]


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    min_p: float = 0.005
    max_tokens: int = 2048
    reasoning_effort: Literal["low", "high", "max"] = "high"
    stop: List[str] = field(default_factory=list)

    def validate(self) -> None:
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0]")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError("min_p must be in [0.0, 1.0]")
        if not (1 <= self.max_tokens <= 32768):
            raise ValueError("max_tokens must be between 1 and 32768")
        if self.reasoning_effort not in ("low", "high", "max"):
            raise ValueError("reasoning_effort must be 'low', 'high', or 'max'")


@dataclass
class StreamEvent:
    kind: Literal["prefill", "thinking", "text", "tool_calls", "done", "error"]
    text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prefill_tps: float = 0.0
    decode_tps: float = 0.0
    inst_tps: float = 0.0
    active_gb: float = 0.0
    peak_gb: float = 0.0
    finish_reason: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None


def sample_next_token(logits: mx.array, params: SamplingParams) -> mx.array:
    """Sample a scalar token ID array on Metal GPU (supports temperature, min_p, top_p)."""
    if params.temperature <= 0.0:
        return mx.argmax(logits, axis=-1)

    probs = mx.softmax(logits / params.temperature, axis=-1)

    if params.min_p > 0.0:
        max_p = mx.max(probs, axis=-1, keepdims=True)
        probs = mx.where(probs >= max_p * params.min_p, probs, 0.0)

    if params.top_p < 1.0:
        sorted_idx = mx.argsort(-probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, sorted_idx, axis=-1)
        cumsum = mx.cumsum(sorted_probs, axis=-1)
        # Keep first token that crosses top_p as well
        keep = (cumsum - sorted_probs) <= params.top_p
        sorted_probs = mx.where(keep, sorted_probs, 0.0)
        # Sample directly in sorted space, then map back
        sorted_probs = sorted_probs / mx.maximum(
            mx.sum(sorted_probs, axis=-1, keepdims=True), 1e-12
        )
        sampled_pos = mx.random.categorical(mx.log(mx.maximum(sorted_probs, 1e-12)))
        return sorted_idx[sampled_pos]

    probs = probs / mx.maximum(mx.sum(probs, axis=-1, keepdims=True), 1e-12)
    return mx.random.categorical(mx.log(mx.maximum(probs, 1e-12)))


def parse_mistral_tool_calls(raw_tool_str: str) -> List[Dict[str, Any]]:
    """Parse Mistral `[TOOL_CALLS]` JSON payload into OpenAI-style tool_calls list."""
    raw = raw_tool_str.strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = [parsed]
        calls = []
        for idx, item in enumerate(parsed):
            name = item.get("name", "")
            args = item.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            calls.append({
                "id": item.get("id") or f"call_{idx}_{int(time.time() * 1000) % 100000}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            })
        return calls
    except json.JSONDecodeError:
        return []


def _to_mistral_messages(messages: List[Dict[str, Any]]) -> List[Any]:
    """Convert OpenAI/Anthropic-normalized chat messages into mistral-common objects."""
    out = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            # Flatten structured content blocks (OpenAI / Anthropic format) to text
            parts = []
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    parts.append(blk.get("text", ""))
                elif isinstance(blk, str):
                    parts.append(blk)
            content = "\n".join(parts)

        if role == "system":
            out.append(SystemMessage(content=content))
        elif role == "assistant":
            out.append(AssistantMessage(content=content))
        elif role == "tool":
            out.append(
                ToolMessage(
                    content=content,
                    tool_call_id=msg.get("tool_call_id", "call_0"),
                    name=msg.get("name", "tool"),
                )
            )
        else:
            out.append(UserMessage(content=content))
    return out


def _to_mistral_tools(tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Tool]]:
    if not tools:
        return None
    out = []
    for t in tools:
        fn = t.get("function", t)
        out.append(
            Tool(
                function=Function(
                    name=fn["name"],
                    description=fn.get("description", ""),
                    parameters=fn.get("parameters") or fn.get("input_schema") or {},
                )
            )
        )
    return out


class NemoChonkEngine:
    """Thread-safe MLX inference engine backed by a single dedicated Metal worker thread."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.load_seconds: float = 0.0
        self.active_gb: float = 0.0
        self.peak_gb: float = 0.0
        self._ready = threading.Event()
        self._load_error: Optional[Exception] = None
        self._job_queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._cancel_lock = threading.Lock()
        self._current_cancel: Optional[threading.Event] = None

        self._worker = threading.Thread(
            target=self._worker_loop, name="nemochonk-mlx-worker", daemon=True
        )
        self._worker.start()
        self._ready.wait()
        if self._load_error is not None:
            raise self._load_error

    def _worker_loop(self) -> None:
        try:
            if mx.metal.is_available():
                max_ws = mx.device_info()["max_recommended_working_set_size"]
                mx.set_wired_limit(max_ws)

            t0 = time.time()
            model, _ = load_model(self.model_dir)
            self.load_seconds = time.time() - t0
            tokenizer = MistralTokenizer.from_file(str(self.model_dir / "tekken.json"))

            # Pre-compile Metal shaders for both prefill (T>1) and decode (T=1)
            cache = model.make_cache()
            idx_cache = model.make_indexer_caches()
            o1 = model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=cache, indexer_caches=idx_cache)
            mx.eval(o1)
            o2 = model(mx.array([[5]], dtype=mx.int32), cache=cache, indexer_caches=idx_cache)
            mx.eval(o2)
            del cache, idx_cache, o1, o2
            mx.clear_cache()

            self.active_gb = round(mx.get_active_memory() / 1e9, 2)
            self.peak_gb = round(mx.get_peak_memory() / 1e9, 2)
        except Exception as exc:
            self._load_error = exc
            self._ready.set()
            return

        self._ready.set()

        while True:
            job = self._job_queue.get()
            if job is None:
                break
            self._run_job(model, tokenizer, job)

    def _run_job(self, model, tokenizer: MistralTokenizer, job: Dict[str, Any]) -> None:
        out_q: queue.Queue = job["out_q"]
        cancel: threading.Event = job["cancel"]
        params: SamplingParams = job["params"]
        try:
            if cancel.is_set():
                return

            req = ChatCompletionRequest(
                messages=_to_mistral_messages(job["messages"]),
                tools=_to_mistral_tools(job.get("tools")),
                reasoning_effort=params.reasoning_effort,
            )
            prompt_ids = tokenizer.encode_chat_completion(req).tokens
            eos_id = tokenizer.instruct_tokenizer.tokenizer.eos_id

            cache = model.make_cache()
            idx_cache = model.make_indexer_caches()

            # Prefill (async_eval so first decode overlaps with CPU)
            t0 = time.perf_counter()
            logits = model(
                mx.array([prompt_ids], dtype=mx.int32),
                cache=cache,
                indexer_caches=idx_cache,
            )
            y = sample_next_token(logits[0, -1], params)
            mx.async_eval(y)

            # Pipelined decode loop: ALWAYS launch GPU step t+1 BEFORE syncing y.item()
            n_gen = 0
            in_think = False
            in_tool = False
            tool_buf = ""
            text_tail = ""
            finish_reason = "length"
            t_dec: Optional[float] = None
            win_times: deque[float] = deque(maxlen=10)

            for _ in range(params.max_tokens):
                if cancel.is_set():
                    finish_reason = "cancelled"
                    break

                # Kick off GPU token t+1 BEFORE blocking on token t
                next_logits = model(
                    y.reshape(1, 1), cache=cache, indexer_caches=idx_cache
                )
                next_y = sample_next_token(next_logits[0, -1], params)
                mx.async_eval(next_y)

                # Now sync token t while GPU computes token t+1
                tok_id = int(y.item())
                now = time.perf_counter()

                if t_dec is None:
                    prefill_s = max(now - t0, 1e-4)
                    self.active_gb = round(mx.get_active_memory() / 1e9, 2)
                    self.peak_gb = round(mx.get_peak_memory() / 1e9, 2)
                    out_q.put(
                        StreamEvent(
                            kind="prefill",
                            prompt_tokens=len(prompt_ids),
                            prefill_tps=round(len(prompt_ids) / prefill_s, 1),
                            active_gb=self.active_gb,
                            peak_gb=self.peak_gb,
                        )
                    )
                    t_dec = now
                    win_times.append(now)

                if tok_id == eos_id:
                    finish_reason = "stop"
                    break

                n_gen += 1

                if tok_id == THINK_START_TOKEN_ID:
                    in_think = True
                    y = next_y
                    continue
                if tok_id == THINK_END_TOKEN_ID:
                    in_think = False
                    y = next_y
                    continue
                if tok_id == TOOL_CALLS_TOKEN_ID:
                    in_tool = True
                    y = next_y
                    continue

                piece = tokenizer.decode([tok_id])
                if in_tool:
                    tool_buf += piece
                    y = next_y
                    continue

                win_times.append(now)
                inst_tps = (
                    (len(win_times) - 1) / (now - win_times[0])
                    if len(win_times) >= 2 and (now - win_times[0]) > 1e-3
                    else 0.0
                )
                elapsed = now - t_dec
                avg_tps = (
                    (n_gen - 1) / elapsed
                    if (n_gen > 1 and elapsed > 1e-3)
                    else inst_tps
                )

                if (n_gen & 15) == 0:
                    self.active_gb = round(mx.get_active_memory() / 1e9, 2)
                    self.peak_gb = round(mx.get_peak_memory() / 1e9, 2)

                out_q.put(
                    StreamEvent(
                        kind="thinking" if in_think else "text",
                        text=piece,
                        prompt_tokens=len(prompt_ids),
                        completion_tokens=n_gen,
                        decode_tps=round(min(avg_tps, 250.0), 1),
                        inst_tps=round(min(inst_tps, 250.0), 1),
                        active_gb=self.active_gb,
                        peak_gb=self.peak_gb,
                    )
                )

                if not in_think and params.stop:
                    text_tail = (text_tail + piece)[-64:]
                    if any(s in text_tail for s in params.stop):
                        finish_reason = "stop"
                        break

                y = next_y

            mx.synchronize()
            if tool_buf:
                parsed_calls = parse_mistral_tool_calls(tool_buf)
                if parsed_calls:
                    finish_reason = "tool_calls"
                    out_q.put(
                        StreamEvent(
                            kind="tool_calls",
                            tool_calls=parsed_calls,
                            prompt_tokens=len(prompt_ids),
                            completion_tokens=n_gen,
                        )
                    )

            total_dec = max(time.perf_counter() - t_dec, 1e-4)
            final_tps = round(max(n_gen - 1, 1) / total_dec, 1) if n_gen > 0 else 0.0
            out_q.put(
                StreamEvent(
                    kind="done",
                    prompt_tokens=len(prompt_ids),
                    completion_tokens=n_gen,
                    decode_tps=final_tps,
                    active_gb=self.active_gb,
                    peak_gb=self.peak_gb,
                    finish_reason=finish_reason,
                )
            )
        except Exception as exc:
            out_q.put(StreamEvent(kind="error", error=str(exc)))
        finally:
            mx.clear_cache()
            out_q.put(None)

    def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        params: Optional[SamplingParams] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        cancel: Optional[threading.Event] = None,
    ) -> Generator[StreamEvent, None, None]:
        """Stream structured events (`prefill`, `thinking`, `text`, `tool_calls`, `done`)."""
        params = params or SamplingParams()
        params.validate()
        cancel_ev = cancel or threading.Event()

        with self._cancel_lock:
            self._current_cancel = cancel_ev

        out_q: "queue.Queue[Optional[StreamEvent]]" = queue.Queue()
        self._job_queue.put({
            "messages": messages,
            "params": params,
            "tools": tools,
            "out_q": out_q,
            "cancel": cancel_ev,
        })

        try:
            while True:
                ev = out_q.get()
                if ev is None:
                    break
                yield ev
        finally:
            cancel_ev.set()

    def shutdown(self) -> None:
        self._job_queue.put(None)
        self._worker.join(timeout=5)
