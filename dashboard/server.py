"""Local HTTP + SSE server for the NemoChonk-95B MLX live dashboard.

Loads the model ONCE on startup (warm prefill on every request) and serves
the editorial interface at http://127.0.0.1:8055.

Usage:
  .venv/bin/python dashboard/server.py --model models/nemochonk_q3_mixed
  (or --demo to preview the UI without loading 42 GB weights)
"""

import argparse
import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
FONTS_DIR = Path("/Users/paulwitczak/Documents/Projets/PaulWCZ_Portfolio/da/assets/fonts")

MODEL = None
TOKENIZER = None
DEMO_MODE = False
LOAD_SECONDS = 0.0
GEN_LOCK = threading.Lock()


def load_runtime(model_dir: Path):
    global MODEL, TOKENIZER, LOAD_SECONDS
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from nemochonk_mlx.loader import load_model

    if mx.metal.is_available():
        max_ws = mx.device_info()["max_recommended_working_set_size"]
        mx.set_wired_limit(max_ws)

    t0 = time.time()
    MODEL, _ = load_model(model_dir)
    LOAD_SECONDS = time.time() - t0
    TOKENIZER = MistralTokenizer.from_file(str(model_dir / "tekken.json"))
    print(
        f"[NemoChonk] Model loaded in {LOAD_SECONDS:.1f}s | "
        f"Metal active: {mx.get_active_memory() / 1e9:.2f} GB"
    )


def sample_next_token_mx(logits: mx.array, temperature: float, min_p: float) -> mx.array:
    if temperature <= 0.0:
        return mx.argmax(logits, axis=-1)
    probs = mx.softmax(logits / temperature, axis=-1)
    if min_p > 0.0:
        max_p = mx.max(probs, axis=-1, keepdims=True)
        probs = mx.where(probs >= max_p * min_p, probs, 0.0)
        probs = probs / mx.sum(probs, axis=-1, keepdims=True)
    return mx.random.categorical(mx.log(mx.maximum(probs, 1e-12)))


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # Keep terminal clean

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self._send_bytes((DASHBOARD_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            return

        if self.path.startswith("/fonts/"):
            fname = self.path.removeprefix("/fonts/")
            fpath = FONTS_DIR / fname
            if fpath.exists() and fpath.is_file():
                ctype = mimetypes.guess_type(str(fpath))[0] or "font/woff2"
                self._send_bytes(fpath.read_bytes(), ctype)
                return
            self.send_error(404)
            return

        if self.path == "/api/status":
            active_gb = 42.36 if DEMO_MODE else round(mx.get_active_memory() / 1e9, 2)
            peak_gb = 42.66 if DEMO_MODE else round(mx.get_peak_memory() / 1e9, 2)
            payload = {
                "demo": DEMO_MODE,
                "device": "Apple M4 Pro · 64 GB Unified Memory",
                "model": "NemoChonk-Nano-95B-A7B-Preview",
                "quant": "Q3-Mixed (3-bit experts · 4-bit linears)",
                "load_seconds": round(LOAD_SECONDS, 1) if not DEMO_MODE else 8.7,
                "active_gb": active_gb,
                "peak_gb": peak_gb,
                "total_gb": 64.0,
            }
            self._send_bytes(json.dumps(payload).encode("utf-8"), "application/json")
            return

        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/generate":
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = body.get("prompt", "Combien y a-t-il de nombres premiers inférieurs à 100 ?")
        effort = body.get("reasoning_effort", "low")
        max_tokens = int(body.get("max_tokens", 256))
        temperature = float(body.get("temperature", 0.7))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def emit(event: dict):
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
            self.wfile.flush()

        if DEMO_MODE:
            # Simulated replay of real M4 Pro timings when running UI preview without 42GB loaded
            demo_text = (
                "Il y a **25 nombres premiers** inférieurs à 100 :\n\n"
                "2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, "
                "53, 59, 61, 67, 71, 73, 79, 83, 89 et 97."
            )
            emit({"type": "prefill", "prompt_tokens": 37, "prefill_tps": 142.0, "active_gb": 42.36})
            words = demo_text.split(" ")
            for idx, w in enumerate(words, 1):
                time.sleep(0.02)
                emit({
                    "type": "token",
                    "text": ("" if idx == 1 else " ") + w,
                    "n_tokens": idx,
                    "tps": round(49.5 + (idx % 5) * 0.6, 1),
                    "active_gb": 42.36,
                    "peak_gb": 42.66,
                })
            emit({"type": "done", "n_tokens": len(words), "avg_tps": 51.2, "peak_gb": 42.66})
            return

        with GEN_LOCK:
            from mistral_common.protocol.instruct.messages import UserMessage
            from mistral_common.protocol.instruct.request import ChatCompletionRequest

            req = ChatCompletionRequest(
                messages=[UserMessage(content=prompt)],
                reasoning_effort=effort,
            )
            prompt_ids = TOKENIZER.encode_chat_completion(req).tokens
            eos_id = TOKENIZER.instruct_tokenizer.tokenizer.eos_id

            cache = MODEL.make_cache()
            idx_cache = MODEL.make_indexer_caches()

            t0 = time.perf_counter()
            inp = mx.array([prompt_ids], dtype=mx.int32)
            logits = MODEL(inp, cache=cache, indexer_caches=idx_cache)
            y = sample_next_token_mx(logits[0, -1], temperature, 0.005)
            mx.async_eval(y)

            n_gen = 0
            t_dec = None
            t_prev = None

            for _ in range(max_tokens):
                next_logits = MODEL(y.reshape(1, 1), cache=cache, indexer_caches=idx_cache)
                next_y = sample_next_token_mx(next_logits[0, -1], temperature, 0.005)
                mx.async_eval(next_y)

                tok_id = int(y.item())
                now = time.perf_counter()

                if t_dec is None:
                    prefill_s = now - t0
                    emit({
                        "type": "prefill",
                        "prompt_tokens": len(prompt_ids),
                        "prefill_tps": round(len(prompt_ids) / max(prefill_s, 1e-6), 1),
                        "prefill_s": round(prefill_s, 2),
                        "active_gb": round(mx.get_active_memory() / 1e9, 2),
                    })
                    t_dec = now
                    t_prev = now

                if tok_id == eos_id:
                    break

                n_gen += 1
                inst_tps = 1.0 / max(now - t_prev, 1e-4)
                avg_tps = n_gen / max(now - t_dec, 1e-4)
                t_prev = now

                emit({
                    "type": "token",
                    "text": TOKENIZER.decode([tok_id]),
                    "n_tokens": n_gen,
                    "tps": round(avg_tps, 1),
                    "inst_tps": round(min(inst_tps, 120.0), 1),
                    "active_gb": round(mx.get_active_memory() / 1e9, 2),
                    "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
                })
                y = next_y

            total_dec = max(time.perf_counter() - (t_dec or t0), 1e-4)
            emit({
                "type": "done",
                "n_tokens": n_gen,
                "avg_tps": round(n_gen / total_dec, 1),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            })


def main():
    global DEMO_MODE
    parser = argparse.ArgumentParser(description="NemoChonk MLX Live Dashboard")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/nemochonk_q3_mixed")
    parser.add_argument("--port", type=int, default=8055)
    parser.add_argument("--demo", action="store_true", help="UI preview mode without loading 42GB weights")
    args = parser.parse_args()

    DEMO_MODE = args.demo
    if not DEMO_MODE:
        load_runtime(args.model)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler)
    print(f"Dashboard running at http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
