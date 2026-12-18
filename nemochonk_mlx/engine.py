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

import base64
import io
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
    ImageChunk,
    SystemMessage,
    TextChunk,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from .hardware import HardwareProfile, detect_hardware_profile, enforce_jetsam_guardrail
from .loader import load_model
from .mtp import MistralLarge5MTP, load_mtp_head
from .prefix_cache import (
    HybridPrefixCache,
    restore_hybrid_state,
    snapshot_hybrid_state,
)
from .vision import (
    MistralLarge5VisionTower,
    load_vision_tower,
    splice_vision_embeddings,
)

# Tekken v15 control token IDs (verified from reference/tekken.json)
TOOL_CALLS_TOKEN_ID = 9    # [TOOL_CALLS]
ARGS_TOKEN_ID = 32         # [ARGS]
THINK_START_TOKEN_ID = 34  # [THINK]
THINK_END_TOKEN_ID = 35    # [/THINK]


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    min_p: float = 0.005
    max_tokens: int = 16384
    reasoning_effort: Literal["low", "high", "max"] = "high"
    stop: List[str] = field(default_factory=list)

    def validate(self) -> None:
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0]")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError("min_p must be in [0.0, 1.0]")
        if not (1 <= self.max_tokens <= 131072):
            raise ValueError("max_tokens must be between 1 and 131072")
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
    mtp_enabled: bool = False
    mtp_accept_rate: float = 0.0
    mtp_tokens_per_step: float = 1.0
    cached_prefix_tokens: int = 0


def _filtered_probs(logits: mx.array, params: SamplingParams) -> mx.array:
    """Apply temperature, min_p, and top_p to logits and return normalized probabilities."""
    probs = mx.softmax(logits.astype(mx.float32) / params.temperature, axis=-1)

    if params.min_p > 0.0:
        max_p = mx.max(probs, axis=-1, keepdims=True)
        probs = mx.where(probs >= max_p * params.min_p, probs, 0.0)

    if params.top_p < 1.0:
        sorted_idx = mx.argsort(-probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, sorted_idx, axis=-1)
        cumsum = mx.cumsum(sorted_probs, axis=-1)
        keep = (cumsum - sorted_probs) <= params.top_p
        # Scatter zeroed mask back to original vocab order
        inv_idx = mx.argsort(sorted_idx, axis=-1)
        keep_orig = mx.take_along_axis(keep, inv_idx, axis=-1)
        probs = mx.where(keep_orig, probs, 0.0)

    return probs / mx.maximum(mx.sum(probs, axis=-1, keepdims=True), 1e-12)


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


def rollback_hybrid_cache(
    layer_specs,
    cache: List[Any],
    idx_cache: List[Optional[Dict[str, mx.array]]],
    snaps: List[Optional[List[Any]]],
    n_keep: int,
    n_total: int,
) -> None:
    """Roll back hybrid GDP + DSA caches from `n_total` verified tokens to `n_keep`."""
    n_drop = n_total - n_keep
    if n_drop <= 0:
        return
    for spec, c, ic, s in zip(layer_specs, cache, idx_cache, snaps):
        if spec.is_linear_attention:
            c[0], c[1] = s[n_keep - 1]
        else:
            c.offset -= n_drop
            if ic is not None and "k" in ic:
                ic["k"] = ic["k"][:, :, : c.offset, :]


def mtp_speculative_step(
    model,
    mtp: MistralLarge5MTP,
    cache: List[Any],
    idx_cache: List[Optional[Dict[str, mx.array]]],
    mtp_cache,
    mtp_ic: Dict[str, mx.array],
    last_tok_id: int,
    cur_mtp_h: mx.array,
    params: SamplingParams,
    depth: int = 3,
):
    """Run one depth-K MTP draft + target verify + exact hybrid cache rollback step.

    Returns:
        accepted_tokens: list of `n_accepted + 1` newly produced token IDs `[d_1..d_{n_acc}, bonus]`
        next_last_tok_id: the bonus token (not yet committed to target cache)
        next_mtp_h: `[1, 1, D]` MTP hidden state predicting the next draft after `bonus`
        n_accepted: number of accepted draft tokens in `[0, depth]`
    """
    greedy = params.temperature <= 0.0
    n_draft_pushed = depth - 1

    # 1. Draft `depth` tokens sequentially on GPU (zero host syncs!)
    draft_arrs: List[mx.array] = []
    draft_probs: List[mx.array] = []
    h_cur = cur_mtp_h
    for step_idx in range(depth):
        d_logits = model.project_logits(h_cur)[0, 0]
        if greedy:
            d_tok = mx.argmax(d_logits, axis=-1)
        else:
            q = _filtered_probs(d_logits, params)
            d_tok = mx.random.categorical(mx.log(mx.maximum(q, 1e-12)))
            draft_probs.append(q)
        draft_arrs.append(d_tok)
        if step_idx + 1 < depth:
            h_cur = mtp(
                model.model.embed_tokens(d_tok.reshape(1, 1)),
                h_cur,
                cache=mtp_cache,
                indexer_cache=mtp_ic,
            )

    # 2. Verify `[last_tok, d_1, ..., d_depth]` in ONE target forward pass
    last_arr = mx.array(last_tok_id, dtype=mx.int32)
    verify_ids = mx.stack([last_arr, *draft_arrs]).reshape(1, depth + 1)
    snaps = [[] if spec.is_linear_attention else None for spec in model.model.layer_specs]
    target_logits, target_hidden = model.forward_with_hidden(
        verify_ids,
        cache=cache,
        indexer_caches=idx_cache,
        verify_snapshots=snaps,
    )

    # 3. Exact verification (greedy match or Leviathan rejection sampling)
    if greedy:
        target_toks = mx.argmax(target_logits[0], axis=-1)
        mx.eval(verify_ids, target_toks, target_hidden)
        draft_ids = verify_ids[0, 1:].tolist()
        t_ids = target_toks.tolist()

        n_accepted = 0
        bonus_tok = t_ids[depth]
        for i in range(depth):
            if draft_ids[i] == t_ids[i]:
                n_accepted += 1
            else:
                bonus_tok = t_ids[i]
                break
    else:
        p_all = _filtered_probs(target_logits[0], params)  # [depth + 1, V]
        q_all = mx.stack(draft_probs, axis=0)              # [depth, V]
        d_idx = mx.stack(draft_arrs)
        idx_row = mx.arange(depth)
        p_d = p_all[idx_row, d_idx]
        q_d = q_all[idx_row, d_idx]
        u = mx.random.uniform(shape=(depth,))
        accept_flags = u * q_d <= p_d
        mx.eval(d_idx, accept_flags, p_all, q_all, target_hidden)

        draft_ids = d_idx.tolist()
        flags = accept_flags.tolist()
        n_accepted = 0
        for ok in flags:
            if ok:
                n_accepted += 1
            else:
                break

        if n_accepted < depth:
            res = mx.maximum(p_all[n_accepted] - q_all[n_accepted], 0.0)
            res_sum = mx.sum(res)
            if float(res_sum.item()) > 1e-12:
                res = res / res_sum
                bonus_arr = mx.random.categorical(mx.log(mx.maximum(res, 1e-12)))
            else:
                bonus_arr = mx.argmax(p_all[n_accepted], axis=-1)
        else:
            bonus_arr = mx.random.categorical(
                mx.log(mx.maximum(p_all[depth], 1e-12))
            )
        bonus_tok = int(bonus_arr.item())

    accepted_tokens = draft_ids[:n_accepted] + [bonus_tok]
    n_keep = n_accepted + 1

    # 4. Roll back target hybrid cache to `n_keep` tokens
    rollback_hybrid_cache(
        model.model.layer_specs, cache, idx_cache, snaps, n_keep=n_keep, n_total=depth + 1
    )

    # 5. Roll back MTP cache by `n_draft_pushed` and refresh with true target hidden states
    if n_draft_pushed > 0:
        mtp_cache.offset -= n_draft_pushed
        if "k" in mtp_ic:
            mtp_ic["k"] = mtp_ic["k"][:, :, : mtp_cache.offset, :]

    accepted_arr = mx.array([accepted_tokens], dtype=mx.int32)
    next_mtp_h = mtp(
        model.model.embed_tokens(accepted_arr),
        target_hidden[:, :n_keep, :],
        cache=mtp_cache,
        indexer_cache=mtp_ic,
    )[:, -1:, :]
    # Pipeline GPU MTP refresh with CPU token decoding/streaming
    mx.async_eval(next_mtp_h)

    return accepted_tokens, bonus_tok, next_mtp_h, n_accepted


def parse_mistral_tool_calls(raw_tool_str: str) -> List[Dict[str, Any]]:
    """Parse Mistral `[TOOL_CALLS]` payload (both Tekken v15 `name[ARGS]{...}` and JSON list)."""
    raw = raw_tool_str.strip()
    if not raw:
        return []
    # Tekken v15 format: `<name>[ARGS]<json>` (possibly multiple separated by `[TOOL_CALLS]`)
    if "[ARGS]" in raw:
        calls: List[Dict[str, Any]] = []
        segments = [s.strip() for s in raw.split("[TOOL_CALLS]") if s.strip()]
        for idx, seg in enumerate(segments):
            if "[ARGS]" not in seg:
                continue
            name, args_str = seg.split("[ARGS]", 1)
            name = name.strip()
            args_str = args_str.strip()
            try:
                parsed_args = json.loads(args_str)
                args_json = json.dumps(parsed_args, ensure_ascii=False)
            except json.JSONDecodeError:
                args_json = args_str
            calls.append({
                "id": f"call_{idx}_{int(time.time() * 1000) % 100000}",
                "type": "function",
                "function": {"name": name, "arguments": args_json},
            })
        return calls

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


def _load_pil_from_block(blk: Dict[str, Any], max_side: int = 1008):
    """Decode a PIL RGB image from OpenAI `image_url`, Anthropic `image`, or `image_path`.

    Caps the longest side to `max_side` (default 1008px, a multiple of 28) so Pixtral ViT
    stays fast (~1-2s) and within 64 GB unified memory without triggering macOS swap.
    """
    from PIL import Image

    img = None
    btype = blk.get("type")
    if btype == "image_url":
        url = blk.get("image_url", "")
        if isinstance(url, dict):
            url = url.get("url", "")
        if url.startswith("data:") and ";base64," in url:
            raw = base64.b64decode(url.split(";base64,", 1)[1])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        elif url and Path(url).exists():
            img = Image.open(url).convert("RGB")
    elif btype == "image":
        src = blk.get("source", {})
        if isinstance(src, dict) and src.get("type") == "base64" and src.get("data"):
            raw = base64.b64decode(src["data"])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
    elif btype == "image_path" and blk.get("path"):
        img = Image.open(blk["path"]).convert("RGB")

    if img is not None and max_side > 0:
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize(
                (max(28, int(w * scale)), max(28, int(h * scale))),
                Image.Resampling.LANCZOS,
            )
    return img


def _to_mistral_messages(messages: List[Dict[str, Any]]) -> List[Any]:
    """Convert OpenAI/Anthropic-normalized chat messages (text + images) into mistral-common objects."""
    out = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            if role == "user":
                chunks = []
                for blk in content:
                    if isinstance(blk, str):
                        chunks.append(TextChunk(text=blk))
                    elif isinstance(blk, dict):
                        btype = blk.get("type")
                        if btype == "text":
                            chunks.append(TextChunk(text=blk.get("text", "")))
                        elif btype in ("image_url", "image", "image_path"):
                            pil_img = _load_pil_from_block(blk)
                            if pil_img is not None:
                                chunks.append(ImageChunk(image=pil_img))
                out.append(UserMessage(content=chunks if chunks else ""))
                continue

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
            raw_tcs = msg.get("tool_calls")
            tc_objs = None
            if raw_tcs:
                tc_objs = []
                for idx, tc in enumerate(raw_tcs):
                    fn = tc.get("function", tc)
                    a = fn.get("arguments", "{}")
                    if not isinstance(a, str):
                        a = json.dumps(a, ensure_ascii=False)
                    tc_objs.append(
                        ToolCall(
                            id=tc.get("id") or f"call_{idx}",
                            function=FunctionCall(name=fn.get("name", ""), arguments=a),
                        )
                    )
            out.append(AssistantMessage(content=content or ("" if not tc_objs else None), tool_calls=tc_objs))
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


PREFILL_STEP_SIZE = 512


def _chunked_prefill(
    model,
    prefill_ids: List[int],
    fused_embeds: Optional[mx.array],
    cache: List[Any],
    idx_cache: List[Optional[Dict[str, mx.array]]],
    need_all_hidden: bool = False,
    step_size: int = PREFILL_STEP_SIZE,
):
    """Run prefill in bounded chunks (`step_size=512`) to keep peak Metal RAM flat on 64 GB Macs."""
    total = len(prefill_ids)
    hidden_chunks: List[mx.array] = []
    last_logits = None

    for start in range(0, total, step_size):
        end = min(start + step_size, total)
        is_last = end == total
        if fused_embeds is not None:
            chunk_emb = fused_embeds[:, start:end, :]
            if is_last:
                last_logits, h_chunk = model.forward_with_hidden(
                    None, cache=cache, indexer_caches=idx_cache, inputs_embeds=chunk_emb
                )
            else:
                h_chunk = model.model(
                    None, cache=cache, indexer_caches=idx_cache, inputs_embeds=chunk_emb
                )
        else:
            chunk_ids = mx.array([prefill_ids[start:end]], dtype=mx.int32)
            if is_last:
                last_logits, h_chunk = model.forward_with_hidden(
                    chunk_ids, cache=cache, indexer_caches=idx_cache
                )
            else:
                h_chunk = model.model(
                    chunk_ids, cache=cache, indexer_caches=idx_cache
                )

        if need_all_hidden:
            hidden_chunks.append(h_chunk)
        if not is_last:
            mx.eval(h_chunk)
            mx.clear_cache()

    if need_all_hidden:
        all_hidden = (
            mx.concatenate(hidden_chunks, axis=1)
            if len(hidden_chunks) > 1
            else hidden_chunks[0]
        )
    else:
        all_hidden = None
    return last_logits, all_hidden


class NemoChonkEngine:
    """Thread-safe MLX inference engine backed by a single dedicated Metal worker thread."""

    def __init__(
        self,
        model_dir: str | Path,
        use_mtp: bool = True,
        mtp_depth: Optional[int] = None,
        use_prefix_cache: bool = True,
        use_vision: bool = True,
        kv_bits: Optional[int] = 8,
    ):
        self.model_dir = Path(model_dir)
        self.hardware: HardwareProfile = detect_hardware_profile()
        self.use_mtp = use_mtp
        self.mtp_depth = (
            max(1, int(mtp_depth))
            if mtp_depth is not None
            else self.hardware.recommended_mtp_depth
        )
        self.kv_bits = kv_bits
        self.use_prefix_cache = use_prefix_cache
        self.use_vision = use_vision
        self._prefix_cache = HybridPrefixCache(
            max_entries=self.hardware.recommended_prefix_slots
        )
        self.mtp_active: bool = False
        self.vision_active: bool = False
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
            model, args = load_model(self.model_dir)
            mtp: Optional[MistralLarge5MTP] = (
                load_mtp_head(self.model_dir, args) if self.use_mtp else None
            )
            vision: Optional[MistralLarge5VisionTower] = (
                load_vision_tower(self.model_dir) if self.use_vision else None
            )
            self.mtp_active = mtp is not None
            self.vision_active = vision is not None
            self.load_seconds = time.time() - t0
            tokenizer = MistralTokenizer.from_file(str(self.model_dir / "tekken.json"))

            # Pre-compile Metal shaders for prefill (T>1), decode (T=1), and optional MTP
            cache = model.make_cache()
            idx_cache = model.make_indexer_caches()
            o1, h1 = model.forward_with_hidden(
                mx.array([[1, 2, 3, 4]], dtype=mx.int32),
                cache=cache,
                indexer_caches=idx_cache,
            )
            mx.eval(o1, h1)
            o2 = model(mx.array([[5]], dtype=mx.int32), cache=cache, indexer_caches=idx_cache)
            mx.eval(o2)
            if mtp is not None:
                mc, mic = mtp.make_cache()
                mh = mtp(
                    model.model.embed_tokens(mx.array([[2, 3, 4, 5]], dtype=mx.int32)),
                    h1,
                    cache=mc,
                    indexer_cache=mic,
                )
                mx.eval(mh)
                del mc, mic, mh
            del cache, idx_cache, o1, h1, o2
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
            enforce_jetsam_guardrail(self._prefix_cache, self.hardware)
            if mtp is not None:
                self._run_job_mtp(model, mtp, vision, tokenizer, job)
            else:
                self._run_job(model, vision, tokenizer, job)

    def _run_job(
        self,
        model,
        vision: Optional[MistralLarge5VisionTower],
        tokenizer: MistralTokenizer,
        job: Dict[str, Any],
    ) -> None:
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
            encoded = tokenizer.encode_chat_completion(req)
            prompt_ids = encoded.tokens
            has_images = bool(encoded.images)
            eos_id = tokenizer.instruct_tokenizer.tokenizer.eos_id

            hit = (
                self._prefix_cache.match(prompt_ids)
                if (self.use_prefix_cache and not has_images)
                else None
            )
            cached_prefix = len(hit.tokens) if hit is not None else 0
            if hit is not None:
                cache, idx_cache, _, _, _ = restore_hybrid_state(
                    hit, model.model.layer_specs
                )
                prefill_ids = prompt_ids[cached_prefix:]
            else:
                cache = model.make_cache(kv_bits=self.kv_bits)
                idx_cache = model.make_indexer_caches()
                prefill_ids = prompt_ids

            # Prefill in 512-token chunks to prevent Metal activation spikes / macOS swap
            t0 = time.perf_counter()
            fused_embeds: Optional[mx.array] = None
            if has_images and vision is not None:
                vis_embeds = vision.encode_images(encoded.images)
                mx.eval(vis_embeds)
                mx.clear_cache()
                text_embeds = model.model.embed_tokens(
                    mx.array([prefill_ids], dtype=mx.int32)
                )
                fused_embeds = splice_vision_embeddings(
                    prefill_ids, text_embeds, vis_embeds, vision.args.image_token_id
                )
                del vis_embeds, text_embeds
            logits, _ = _chunked_prefill(
                model,
                prefill_ids,
                fused_embeds,
                cache,
                idx_cache,
                need_all_hidden=False,
            )
            del fused_embeds
            y = sample_next_token(logits[0, -1], params)
            if self.use_prefix_cache and not has_images and len(prompt_ids) >= 16:
                self._prefix_cache.put(
                    snapshot_hybrid_state(
                        prompt_ids, model.model.layer_specs, cache, idx_cache
                    )
                )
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
                            cached_prefix_tokens=cached_prefix,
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
                    if in_tool and tool_buf:
                        tool_buf += "[TOOL_CALLS]"
                    in_tool = True
                    y = next_y
                    continue
                if tok_id == ARGS_TOKEN_ID and in_tool:
                    tool_buf += "[ARGS]"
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

            total_dec = max(time.perf_counter() - (t_dec or t0), 1e-4)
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

    def _run_job_mtp(
        self,
        model,
        mtp: MistralLarge5MTP,
        vision: Optional[MistralLarge5VisionTower],
        tokenizer: MistralTokenizer,
        job: Dict[str, Any],
    ) -> None:
        """Speculative decoding loop using the sequential MTP drafter (depth K)."""
        out_q: queue.Queue = job["out_q"]
        cancel: threading.Event = job["cancel"]
        params: SamplingParams = job["params"]
        depth = self.mtp_depth
        try:
            if cancel.is_set():
                return

            req = ChatCompletionRequest(
                messages=_to_mistral_messages(job["messages"]),
                tools=_to_mistral_tools(job.get("tools")),
                reasoning_effort=params.reasoning_effort,
            )
            encoded = tokenizer.encode_chat_completion(req)
            prompt_ids = encoded.tokens
            has_images = bool(encoded.images)
            eos_id = tokenizer.instruct_tokenizer.tokenizer.eos_id

            hit = (
                self._prefix_cache.match(prompt_ids)
                if (self.use_prefix_cache and not has_images)
                else None
            )
            cached_prefix = len(hit.tokens) if hit is not None else 0
            prev_hidden: Optional[mx.array] = None
            if hit is not None and hit.last_hidden is not None and hit.mtp_cache is not None:
                cache, idx_cache, prev_hidden, mtp_cache, mtp_ic = restore_hybrid_state(
                    hit, model.model.layer_specs
                )
                assert mtp_cache is not None and mtp_ic is not None
                prefill_ids = prompt_ids[cached_prefix:]
            else:
                cached_prefix = 0
                cache = model.make_cache(kv_bits=self.kv_bits)
                idx_cache = model.make_indexer_caches()
                mtp_cache, mtp_ic = mtp.make_cache()
                prefill_ids = prompt_ids

            # 1. Target prefill in 512-token chunks (with optional Pixtral Vision) + first token
            t0 = time.perf_counter()
            fused_embeds: Optional[mx.array] = None
            if has_images and vision is not None:
                vis_embeds = vision.encode_images(encoded.images)
                mx.eval(vis_embeds)
                mx.clear_cache()
                text_embeds = model.model.embed_tokens(
                    mx.array([prefill_ids], dtype=mx.int32)
                )
                fused_embeds = splice_vision_embeddings(
                    prefill_ids, text_embeds, vis_embeds, vision.args.image_token_id
                )
                del vis_embeds, text_embeds

            logits, hidden = _chunked_prefill(
                model,
                prefill_ids,
                fused_embeds,
                cache,
                idx_cache,
                need_all_hidden=True,
            )
            y0 = sample_next_token(logits[0, -1], params)
            mx.eval(y0, hidden)
            if len(prefill_ids) > PREFILL_STEP_SIZE:
                mx.clear_cache()
            tok_0 = int(y0.item())
            t_dec = time.perf_counter()

            prefill_s = max(t_dec - t0, 1e-4)
            self.active_gb = round(mx.get_active_memory() / 1e9, 2)
            self.peak_gb = round(mx.get_peak_memory() / 1e9, 2)
            out_q.put(
                StreamEvent(
                    kind="prefill",
                    prompt_tokens=len(prompt_ids),
                    prefill_tps=round(len(prompt_ids) / prefill_s, 1),
                    active_gb=self.active_gb,
                    peak_gb=self.peak_gb,
                    mtp_enabled=True,
                    cached_prefix_tokens=cached_prefix,
                )
            )

            n_gen = 0
            in_think = False
            in_tool = False
            tool_buf = ""
            text_tail = ""
            finish_reason = "length"
            win_events: deque[tuple[float, int]] = deque(maxlen=10)
            win_events.append((t_dec, 0))
            total_steps = 0
            total_drafted = 0
            total_accepted = 0

            def emit_token(tid: int, now: float) -> bool:
                """Emit one token; return True to keep generating, False to stop."""
                nonlocal n_gen, in_think, in_tool, tool_buf, text_tail, finish_reason
                if tid == eos_id:
                    finish_reason = "stop"
                    return False

                n_gen += 1
                if tid == THINK_START_TOKEN_ID:
                    in_think = True
                    return n_gen < params.max_tokens
                if tid == THINK_END_TOKEN_ID:
                    in_think = False
                    return n_gen < params.max_tokens
                if tid == TOOL_CALLS_TOKEN_ID:
                    if in_tool and tool_buf:
                        tool_buf += "[TOOL_CALLS]"
                    in_tool = True
                    return n_gen < params.max_tokens
                if tid == ARGS_TOKEN_ID and in_tool:
                    tool_buf += "[ARGS]"
                    return n_gen < params.max_tokens

                piece = tokenizer.decode([tid])
                if in_tool:
                    tool_buf += piece
                    return n_gen < params.max_tokens

                elapsed = now - t_dec
                avg_tps = (n_gen - 1) / elapsed if (n_gen > 1 and elapsed > 1e-3) else 0.0
                if len(win_events) >= 2 and (now - win_events[0][0]) > 1e-3:
                    inst_tps = (n_gen - win_events[0][1]) / (now - win_events[0][0])
                else:
                    inst_tps = avg_tps

                if (n_gen & 15) == 0:
                    self.active_gb = round(mx.get_active_memory() / 1e9, 2)
                    self.peak_gb = round(mx.get_peak_memory() / 1e9, 2)

                out_q.put(
                    StreamEvent(
                        kind="thinking" if in_think else "text",
                        text=piece,
                        prompt_tokens=len(prompt_ids),
                        completion_tokens=n_gen,
                        decode_tps=round(min(avg_tps, 400.0), 1),
                        inst_tps=round(min(inst_tps, 400.0), 1),
                        active_gb=self.active_gb,
                        peak_gb=self.peak_gb,
                        mtp_enabled=True,
                    )
                )

                if not in_think and params.stop:
                    text_tail = (text_tail + piece)[-64:]
                    if any(s in text_tail for s in params.stop):
                        finish_reason = "stop"
                        return False

                return n_gen < params.max_tokens

            # Emit first token
            keep_going = emit_token(tok_0, t_dec)

            # 2. Prefill MTP cache with shifted prompt suffix + `hidden`
            if keep_going and not cancel.is_set():
                if fused_embeds is not None:
                    tok0_emb = model.model.embed_tokens(mx.array([[tok_0]], dtype=mx.int32))
                    mtp_embeds_in = mx.concatenate([fused_embeds[:, 1:, :], tok0_emb], axis=1)
                    mtp_hidden_in = hidden
                elif prev_hidden is not None:
                    mtp_embeds_in = model.model.embed_tokens(
                        mx.array([prefill_ids + [tok_0]], dtype=mx.int32)
                    )
                    mtp_hidden_in = mx.concatenate([prev_hidden, hidden], axis=1)
                else:
                    mtp_embeds_in = model.model.embed_tokens(
                        mx.array([prompt_ids[1:] + [tok_0]], dtype=mx.int32)
                    )
                    mtp_hidden_in = hidden

                # Feed MTP in chunks for long prompts, then free all prefill tensors before decode
                mtp_total = mtp_embeds_in.shape[1]
                cur_mtp_h = None
                for m_start in range(0, mtp_total, PREFILL_STEP_SIZE):
                    m_end = min(m_start + PREFILL_STEP_SIZE, mtp_total)
                    cur_mtp_h = mtp(
                        mtp_embeds_in[:, m_start:m_end, :],
                        mtp_hidden_in[:, m_start:m_end, :],
                        cache=mtp_cache,
                        indexer_cache=mtp_ic,
                    )[:, -1:, :]
                    if m_end < mtp_total:
                        mx.eval(cur_mtp_h)
                        mx.clear_cache()
                assert cur_mtp_h is not None
                mx.eval(cur_mtp_h)

                # Save exact prefix checkpoint (target at len(prompt_ids), MTP at len(prompt_ids)-1)
                if self.use_prefix_cache and not has_images and len(prompt_ids) >= 16:
                    self._prefix_cache.put(
                        snapshot_hybrid_state(
                            prompt_ids,
                            model.model.layer_specs,
                            cache,
                            idx_cache,
                            last_hidden=hidden[:, -1:, :],
                            mtp_cache=mtp_cache,
                            mtp_ic=mtp_ic,
                        )
                    )
                del fused_embeds, hidden, mtp_embeds_in, mtp_hidden_in
                if mtp_total > PREFILL_STEP_SIZE:
                    mx.clear_cache()
                last_tok = tok_0

                # 3. Speculative loop
                while keep_going:
                    if cancel.is_set():
                        finish_reason = "cancelled"
                        break

                    step_depth = min(depth, max(1, params.max_tokens - n_gen))
                    accepted_tokens, last_tok, cur_mtp_h, n_acc = mtp_speculative_step(
                        model=model,
                        mtp=mtp,
                        cache=cache,
                        idx_cache=idx_cache,
                        mtp_cache=mtp_cache,
                        mtp_ic=mtp_ic,
                        last_tok_id=last_tok,
                        cur_mtp_h=cur_mtp_h,
                        params=params,
                        depth=step_depth,
                    )
                    total_steps += 1
                    total_drafted += step_depth
                    total_accepted += n_acc
                    now = time.perf_counter()
                    win_events.append((now, n_gen + len(accepted_tokens)))

                    for tid in accepted_tokens:
                        if not emit_token(tid, now):
                            keep_going = False
                            break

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
                            mtp_enabled=True,
                        )
                    )

            total_dec = max(time.perf_counter() - t_dec, 1e-4)
            final_tps = round(max(n_gen - 1, 1) / total_dec, 1) if n_gen > 0 else 0.0
            accept_rate = (
                round(total_accepted / total_drafted, 3) if total_drafted > 0 else 0.0
            )
            toks_per_step = (
                round((total_accepted + total_steps) / total_steps, 2)
                if total_steps > 0
                else 1.0
            )
            self.active_gb = round(mx.get_active_memory() / 1e9, 2)
            self.peak_gb = round(mx.get_peak_memory() / 1e9, 2)
            out_q.put(
                StreamEvent(
                    kind="done",
                    prompt_tokens=len(prompt_ids),
                    completion_tokens=n_gen,
                    decode_tps=final_tps,
                    active_gb=self.active_gb,
                    peak_gb=self.peak_gb,
                    finish_reason=finish_reason,
                    mtp_enabled=True,
                    mtp_accept_rate=accept_rate,
                    mtp_tokens_per_step=toks_per_step,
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
