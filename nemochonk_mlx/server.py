"""Production-grade local API server for NemoChonk-95B MLX.

Supports BOTH:
1. OpenAI Chat Completions API (`POST /v1/chat/completions`, `GET /v1/models`)
   — works with OpenAI SDK, Cursor, Cline, Roo Code, etc.
2. Anthropic Messages API (`POST /v1/messages`)
   — works directly with Claude Code:
     `ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local claude --model nemochonk-95b`

Security defaults:
- Binds strictly to 127.0.0.1 by default
- Optional constant-time API key auth (`--api-key` via `Authorization: Bearer` or `x-api-key`)
- 10 MB request body cap (413) & strict parameter validation (400)
- No stack traces leaked in HTTP responses; `X-Content-Type-Options: nosniff`
"""

from __future__ import annotations

import argparse
import hmac
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .engine import NemoChonkEngine, SamplingParams

MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_MODEL_ID = "nemochonk-95b"


def _normalize_anthropic_messages(
    body: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """Translate Anthropic `/v1/messages` payload into normalized internal messages & tools."""
    messages: List[Dict[str, Any]] = []

    sys_prompt = body.get("system")
    if isinstance(sys_prompt, str) and sys_prompt.strip():
        messages.append({"role": "system", "content": sys_prompt})
    elif isinstance(sys_prompt, list):
        txt = "\n".join(
            b.get("text", "") for b in sys_prompt if isinstance(b, dict) and b.get("type") == "text"
        )
        if txt.strip():
            messages.append({"role": "system", "content": txt})

    for msg in body.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            # Preserve text & image blocks; separate tool_result blocks into tool messages
            user_blocks: List[Dict[str, Any]] = []
            text_parts: List[str] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(blk.get("text", ""))
                    user_blocks.append(blk)
                elif btype == "image":
                    user_blocks.append(blk)
                elif btype == "tool_result":
                    res_c = blk.get("content", "")
                    if isinstance(res_c, list):
                        res_c = "\n".join(
                            x.get("text", "") for x in res_c if isinstance(x, dict)
                        )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": blk.get("tool_use_id", "call_0"),
                        "name": "tool",
                        "content": str(res_c),
                    })
            if any(b.get("type") == "image" for b in user_blocks):
                messages.append({"role": role, "content": user_blocks})
            elif text_parts:
                messages.append({"role": role, "content": "\n".join(text_parts)})
        else:
            messages.append({"role": role, "content": str(content)})

    tools = body.get("tools")
    return messages, tools


def make_handler(
    engine: NemoChonkEngine,
    model_id: str = DEFAULT_MODEL_ID,
    api_key: Optional[str] = None,
):
    class APIServerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            token = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
            x_key = self.headers.get("x-api-key", "").strip()
            candidate = token or x_key
            if not candidate or not hmac.compare_digest(candidate, api_key):
                self._send_json(
                    {"error": {"message": "Unauthorized", "type": "authentication_error"}},
                    status=401,
                )
                return False
            return True

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(
                    {"error": {"message": "Invalid Content-Length", "type": "invalid_request_error"}},
                    status=400,
                )
                return None
            if length <= 0 or length > MAX_BODY_BYTES:
                status = 413 if length > MAX_BODY_BYTES else 400
                self._send_json(
                    {"error": {"message": "Invalid or oversized request body", "type": "invalid_request_error"}},
                    status=status,
                )
                return None
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(
                    {"error": {"message": "Malformed JSON body", "type": "invalid_request_error"}},
                    status=400,
                )
                return None

        def _start_sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()

        def _write_sse(self, data_str: str, event: Optional[str] = None) -> bool:
            try:
                prefix = f"event: {event}\n" if event else ""
                self.wfile.write(f"{prefix}data: {data_str}\n\n".encode("utf-8"))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json({
                    "status": "ok",
                    "model": model_id,
                    "active_gb": engine.active_gb,
                    "peak_gb": engine.peak_gb,
                })
                return

            if not self._check_auth():
                return

            if self.path == "/v1/models":
                self._send_json({
                    "object": "list",
                    "data": [{
                        "id": model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "mistralai-local-mlx",
                    }],
                })
                return

            self._send_json(
                {"error": {"message": "Not found", "type": "not_found_error"}},
                status=404,
            )

        def do_POST(self) -> None:
            if not self._check_auth():
                return

            body = self._read_json_body()
            if body is None:
                return

            if self.path == "/v1/chat/completions":
                self._handle_openai_chat(body)
            elif self.path == "/v1/responses":
                self._handle_openai_responses(body)
            elif self.path == "/v1/messages":
                self._handle_anthropic_messages(body)
            else:
                self._send_json(
                    {"error": {"message": "Not found", "type": "not_found_error"}},
                    status=404,
                )

        def _parse_params(self, body: Dict[str, Any]) -> Optional[SamplingParams]:
            stop_raw = body.get("stop") or body.get("stop_sequences") or []
            if isinstance(stop_raw, str):
                stop_raw = [stop_raw]
            effort = body.get("reasoning_effort") or "high"
            if isinstance(body.get("reasoning"), dict) and body["reasoning"].get("effort"):
                effort = body["reasoning"]["effort"]
            if isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "disabled":
                effort = "low"
            max_toks = body.get("max_tokens") or body.get("max_output_tokens") or 16384
            try:
                params = SamplingParams(
                    temperature=float(body.get("temperature", 1.0)),
                    top_p=float(body.get("top_p", 1.0)),
                    min_p=float(body.get("min_p", 0.005)),
                    max_tokens=int(max_toks),
                    reasoning_effort=effort,
                    stop=list(stop_raw),
                )
                params.validate()
                return params
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"error": {"message": str(exc), "type": "invalid_request_error"}},
                    status=400,
                )
                return None

        # ---------------- OpenAI /v1/chat/completions ----------------
        def _handle_openai_chat(self, body: Dict[str, Any]) -> None:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(
                    {"error": {"message": "'messages' must be a non-empty list", "type": "invalid_request_error"}},
                    status=400,
                )
                return

            params = self._parse_params(body)
            if params is None:
                return

            stream = bool(body.get("stream", False))
            tools = body.get("tools")
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            cancel = threading.Event()

            if stream:
                self._start_sse()
                for ev in engine.stream_chat(messages, params=params, tools=tools, cancel=cancel):
                    if ev.kind == "thinking":
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"reasoning_content": ev.text}, "finish_reason": None}],
                        }
                        if not self._write_sse(json.dumps(chunk)):
                            cancel.set()
                            return
                    elif ev.kind == "text":
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": ev.text}, "finish_reason": None}],
                        }
                        if not self._write_sse(json.dumps(chunk)):
                            cancel.set()
                            return
                    elif ev.kind == "tool_calls" and ev.tool_calls:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"tool_calls": ev.tool_calls}, "finish_reason": None}],
                        }
                        if not self._write_sse(json.dumps(chunk)):
                            cancel.set()
                            return
                    elif ev.kind == "done":
                        final_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": ev.finish_reason or "stop"}],
                            "usage": {
                                "prompt_tokens": ev.prompt_tokens,
                                "completion_tokens": ev.completion_tokens,
                                "total_tokens": ev.prompt_tokens + ev.completion_tokens,
                            },
                        }
                        self._write_sse(json.dumps(final_chunk))
                        self._write_sse("[DONE]")
                        return
                    elif ev.kind == "error":
                        self._write_sse(json.dumps({"error": {"message": "Generation error"}}))
                        return
                return

            # Non-streaming OpenAI response
            thinking_parts: List[str] = []
            text_parts: List[str] = []
            tool_calls = None
            prompt_toks = comp_toks = 0
            finish_reason = "stop"
            for ev in engine.stream_chat(messages, params=params, tools=tools, cancel=cancel):
                if ev.kind == "thinking":
                    thinking_parts.append(ev.text)
                elif ev.kind == "text":
                    text_parts.append(ev.text)
                elif ev.kind == "tool_calls":
                    tool_calls = ev.tool_calls
                elif ev.kind == "done":
                    prompt_toks = ev.prompt_tokens
                    comp_toks = ev.completion_tokens
                    finish_reason = ev.finish_reason or "stop"
                elif ev.kind == "error":
                    self._send_json({"error": {"message": "Generation error", "type": "server_error"}}, status=500)
                    return

            msg_obj: Dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if thinking_parts:
                msg_obj["reasoning_content"] = "".join(thinking_parts)
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls

            self._send_json({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
            })

        # ---------------- Anthropic /v1/messages (Claude Code) ----------------
        def _handle_anthropic_messages(self, body: Dict[str, Any]) -> None:
            messages, tools = _normalize_anthropic_messages(body)
            if not messages:
                self._send_json(
                    {"type": "error", "error": {"type": "invalid_request_error", "message": "Empty messages"}},
                    status=400,
                )
                return

            params = self._parse_params(body)
            if params is None:
                return

            stream = bool(body.get("stream", False))
            msg_id = f"msg_{uuid.uuid4().hex[:20]}"
            cancel = threading.Event()

            if stream:
                self._start_sse()
                block_idx = -1
                cur_block_type: Optional[str] = None

                def open_block(btype: str, extra: Optional[Dict[str, Any]] = None) -> bool:
                    nonlocal block_idx, cur_block_type
                    if cur_block_type is not None:
                        if not self._write_sse(json.dumps({"type": "content_block_stop", "index": block_idx}), event="content_block_stop"):
                            return False
                    block_idx += 1
                    cur_block_type = btype
                    blk: Dict[str, Any] = {"type": btype}
                    if btype == "thinking":
                        blk["thinking"] = ""
                    elif btype == "text":
                        blk["text"] = ""
                    if extra:
                        blk.update(extra)
                    return self._write_sse(
                        json.dumps({"type": "content_block_start", "index": block_idx, "content_block": blk}),
                        event="content_block_start",
                    )

                for ev in engine.stream_chat(messages, params=params, tools=tools, cancel=cancel):
                    if ev.kind == "prefill":
                        start_ev = {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "content": [],
                                "model": model_id,
                                "stop_reason": None,
                                "usage": {"input_tokens": ev.prompt_tokens, "output_tokens": 0},
                            },
                        }
                        if not self._write_sse(json.dumps(start_ev), event="message_start"):
                            cancel.set()
                            return
                    elif ev.kind == "thinking":
                        if cur_block_type != "thinking" and not open_block("thinking"):
                            cancel.set()
                            return
                        delta = {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": ev.text}}
                        if not self._write_sse(json.dumps(delta), event="content_block_delta"):
                            cancel.set()
                            return
                    elif ev.kind == "text":
                        if cur_block_type != "text" and not open_block("text"):
                            cancel.set()
                            return
                        delta = {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": ev.text}}
                        if not self._write_sse(json.dumps(delta), event="content_block_delta"):
                            cancel.set()
                            return
                    elif ev.kind == "tool_calls" and ev.tool_calls:
                        for call in ev.tool_calls:
                            fn = call["function"]
                            if not open_block("tool_use", {"id": call["id"], "name": fn["name"], "input": {}}):
                                cancel.set()
                                return
                            delta = {"type": "content_block_delta", "index": block_idx, "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]}}
                            if not self._write_sse(json.dumps(delta), event="content_block_delta"):
                                cancel.set()
                                return
                    elif ev.kind == "done":
                        if cur_block_type is not None:
                            self._write_sse(json.dumps({"type": "content_block_stop", "index": block_idx}), event="content_block_stop")
                        stop_map = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}
                        self._write_sse(
                            json.dumps({
                                "type": "message_delta",
                                "delta": {"stop_reason": stop_map.get(ev.finish_reason or "stop", "end_turn")},
                                "usage": {"output_tokens": ev.completion_tokens},
                            }),
                            event="message_delta",
                        )
                        self._write_sse(json.dumps({"type": "message_stop"}), event="message_stop")
                        return
                return

            # Non-streaming Anthropic response
            thinking_parts: List[str] = []
            text_parts: List[str] = []
            tool_calls = None
            prompt_toks = comp_toks = 0
            finish_reason = "stop"
            for ev in engine.stream_chat(messages, params=params, tools=tools, cancel=cancel):
                if ev.kind == "thinking":
                    thinking_parts.append(ev.text)
                elif ev.kind == "text":
                    text_parts.append(ev.text)
                elif ev.kind == "tool_calls":
                    tool_calls = ev.tool_calls
                elif ev.kind == "done":
                    prompt_toks = ev.prompt_tokens
                    comp_toks = ev.completion_tokens
                    finish_reason = ev.finish_reason or "stop"

            blocks: List[Dict[str, Any]] = []
            if thinking_parts:
                blocks.append({"type": "thinking", "thinking": "".join(thinking_parts)})
            if text_parts:
                blocks.append({"type": "text", "text": "".join(text_parts)})
            if tool_calls:
                for call in tool_calls:
                    fn = call["function"]
                    try:
                        inp_obj = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        inp_obj = {}
                    blocks.append({"type": "tool_use", "id": call["id"], "name": fn["name"], "input": inp_obj})

            stop_map = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}
            self._send_json({
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": blocks,
                "model": model_id,
                "stop_reason": stop_map.get(finish_reason, "end_turn"),
                "usage": {"input_tokens": prompt_toks, "output_tokens": comp_toks},
            })

        # ---------------- OpenAI /v1/responses (Codex / OpenCode) ----------------
        def _handle_openai_responses(self, body: Dict[str, Any]) -> None:
            raw_input = body.get("input")
            messages: List[Dict[str, Any]] = []
            instructions = body.get("instructions")
            if isinstance(instructions, str) and instructions.strip():
                messages.append({"role": "system", "content": instructions})

            if isinstance(raw_input, str) and raw_input.strip():
                messages.append({"role": "user", "content": raw_input})
            elif isinstance(raw_input, list):
                for item in raw_input:
                    if isinstance(item, str):
                        messages.append({"role": "user", "content": item})
                    elif isinstance(item, dict):
                        role = item.get("role", "user")
                        content = item.get("content", "")
                        if isinstance(content, list):
                            norm_blks = []
                            for b in content:
                                if not isinstance(b, dict):
                                    continue
                                bt = b.get("type")
                                if bt in ("input_text", "output_text", "text"):
                                    norm_blks.append({"type": "text", "text": b.get("text", "")})
                                elif bt == "input_image" and b.get("image_url"):
                                    norm_blks.append({"type": "image_url", "image_url": {"url": b["image_url"]}})
                            messages.append({"role": role, "content": norm_blks})
                        else:
                            messages.append({"role": role, "content": str(content)})

            if not messages:
                self._send_json(
                    {"error": {"message": "Missing or empty 'input'", "type": "invalid_request_error"}},
                    status=400,
                )
                return

            params = self._parse_params(body)
            if params is None:
                return

            tools = body.get("tools")
            stream = bool(body.get("stream", False))
            resp_id = f"resp_{uuid.uuid4().hex[:20]}"
            msg_item_id = f"msg_{uuid.uuid4().hex[:16]}"
            created_at = int(time.time())
            cancel = threading.Event()

            if stream:
                self._start_sse()
                if not self._write_sse(
                    json.dumps({
                        "type": "response.created",
                        "response": {
                            "id": resp_id,
                            "object": "response",
                            "created_at": created_at,
                            "status": "in_progress",
                            "model": model_id,
                            "output": [],
                        },
                    }),
                    event="response.created",
                ):
                    cancel.set()
                    return

                text_parts: List[str] = []
                prompt_toks = 0
                comp_toks = 0
                for ev in engine.stream_chat(messages, params=params, tools=tools, cancel=cancel):
                    if ev.kind == "thinking":
                        if not self._write_sse(
                            json.dumps({
                                "type": "response.reasoning_summary_text.delta",
                                "delta": ev.text,
                            }),
                            event="response.reasoning_summary_text.delta",
                        ):
                            cancel.set()
                            return
                    elif ev.kind == "text":
                        text_parts.append(ev.text)
                        if not self._write_sse(
                            json.dumps({
                                "type": "response.output_text.delta",
                                "item_id": msg_item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "delta": ev.text,
                            }),
                            event="response.output_text.delta",
                        ):
                            cancel.set()
                            return
                    elif ev.kind == "done":
                        prompt_toks = ev.prompt_tokens
                        comp_toks = ev.completion_tokens
                        full_text = "".join(text_parts)
                        self._write_sse(
                            json.dumps({
                                "type": "response.completed",
                                "response": {
                                    "id": resp_id,
                                    "object": "response",
                                    "created_at": created_at,
                                    "status": "completed",
                                    "model": model_id,
                                    "output_text": full_text,
                                    "output": [{
                                        "id": msg_item_id,
                                        "type": "message",
                                        "role": "assistant",
                                        "status": "completed",
                                        "content": [{"type": "output_text", "text": full_text}],
                                    }],
                                    "usage": {
                                        "input_tokens": prompt_toks,
                                        "output_tokens": comp_toks,
                                        "total_tokens": prompt_toks + comp_toks,
                                    },
                                },
                            }),
                            event="response.completed",
                        )
                        return
                return

            text_parts = []
            think_parts: List[str] = []
            prompt_toks = 0
            comp_toks = 0
            for ev in engine.stream_chat(messages, params=params, tools=tools, cancel=cancel):
                if ev.kind == "thinking":
                    think_parts.append(ev.text)
                elif ev.kind == "text":
                    text_parts.append(ev.text)
                elif ev.kind == "done":
                    prompt_toks = ev.prompt_tokens
                    comp_toks = ev.completion_tokens
                elif ev.kind == "error":
                    self._send_json(
                        {"error": {"message": "Inference error", "type": "server_error"}},
                        status=500,
                    )
                    return

            full_text = "".join(text_parts)
            output_items: List[Dict[str, Any]] = []
            if think_parts:
                output_items.append({
                    "id": f"rs_{uuid.uuid4().hex[:16]}",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "".join(think_parts)}],
                })
            output_items.append({
                "id": msg_item_id,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": full_text}],
            })
            self._send_json({
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "completed",
                "model": model_id,
                "output_text": full_text,
                "output": output_items,
                "usage": {
                    "input_tokens": prompt_toks,
                    "output_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
            })

    return APIServerHandler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve NemoChonk-95B MLX with OpenAI & Anthropic (Claude Code / Codex) APIs"
    )
    parser.add_argument("--model", type=Path, required=True, help="Converted MLX model dir")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Listen port (default: 8080)")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--api-key", type=str, default=None, help="Optional Bearer / x-api-key secret")
    parser.add_argument("--no-mtp", action="store_true", help="Disable MTP speculative decoding")
    parser.add_argument("--mtp-depth", type=int, default=None, help="MTP draft depth (default: auto by Apple Silicon tier)")
    parser.add_argument("--kv-bits", type=int, default=8, help="DSA KV cache quantization bits (8 or 0 for BF16)")
    args = parser.parse_args()

    print(f"Loading NemoChonk MLX from {args.model}...")
    engine = NemoChonkEngine(
        args.model,
        use_mtp=not args.no_mtp,
        mtp_depth=args.mtp_depth,
        kv_bits=args.kv_bits if args.kv_bits > 0 else None,
    )
    hw = engine.hardware
    mtp_tag = f"MTP depth={engine.mtp_depth}" if engine.mtp_active else "MTP off"
    vis_tag = "Vision on" if engine.vision_active else "Vision off"
    kv_tag = f"KV {engine.kv_bits}-bit" if engine.kv_bits else "KV BF16"
    print(
        f"Loaded & warmed up in {engine.load_seconds:.1f}s | {hw.device_name} ({hw.total_memory_gb:.0f} GB) | "
        f"{mtp_tag} | {vis_tag} | {kv_tag} | Metal active: {engine.active_gb:.2f} GB"
    )
    print(f"OpenAI Chat      : http://{args.host}:{args.port}/v1/chat/completions")
    print(f"OpenAI Responses : http://{args.host}:{args.port}/v1/responses")
    print(f"Anthropic API    : http://{args.host}:{args.port}/v1/messages")
    print(
        f"Claude Code   : ANTHROPIC_BASE_URL=http://{args.host}:{args.port} "
        f"ANTHROPIC_API_KEY={args.api_key or 'local'} claude --model {args.model_id}"
    )

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(engine, model_id=args.model_id, api_key=args.api_key),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        engine.shutdown()


if __name__ == "__main__":
    main()
