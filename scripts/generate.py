"""High-performance MLX inference runner for NemoChonk-Nano-95B-A7B-Preview.

Runtime optimizations:
- `mx.set_wired_limit` set to Metal's max recommended working set size
- `mx.async_eval` pipelining: GPU computes token t+1 while CPU decodes/prints token t
- Official Tekken v15 tokenizer via `mistral-common>=1.13.0` with `reasoning_effort` support
"""

import argparse
import time
from pathlib import Path

import mlx.core as mx
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from nemochonk_mlx.loader import load_model


def sample_next_token_mx(
    logits: mx.array, temperature: float = 1.0, min_p: float = 0.005
) -> mx.array:
    """Retourne le token suivant sous forme d'un array MLX scalaire (pour async_eval pipelining)."""
    if temperature <= 0.0:
        return mx.argmax(logits, axis=-1)

    probs = mx.softmax(logits / temperature, axis=-1)
    if min_p > 0.0:
        max_p = mx.max(probs, axis=-1, keepdims=True)
        probs = mx.where(probs >= max_p * min_p, probs, 0.0)
        probs = probs / mx.sum(probs, axis=-1, keepdims=True)

    return mx.random.categorical(mx.log(mx.maximum(probs, 1e-12)))


def main():
    parser = argparse.ArgumentParser(description="Generate text with NemoChonk MLX")
    parser.add_argument("--model", type=Path, required=True, help="Converted MLX model dir")
    parser.add_argument(
        "--prompt",
        type=str,
        default="How many prime numbers are there below 100? Answer concisely.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "high", "max"],
        default="high",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.005)
    args = parser.parse_args()

    # Set wired memory limit to max recommended Metal working set
    if mx.metal.is_available():
        max_ws = mx.device_info()["max_recommended_working_set_size"]
        mx.set_wired_limit(max_ws)
        print(f"Metal wired limit set to {max_ws / 1e9:.2f} GB")

    print(f"Loading model from {args.model}...")
    t_load = time.time()
    model, _ = load_model(args.model)
    print(
        f"Loaded in {time.time() - t_load:.1f}s | "
        f"Metal active: {mx.get_active_memory() / 1e9:.2f} GB | "
        f"Peak: {mx.get_peak_memory() / 1e9:.2f} GB"
    )

    tekken_path = args.model / "tekken.json"
    tokenizer = MistralTokenizer.from_file(str(tekken_path))
    req = ChatCompletionRequest(
        messages=[UserMessage(content=args.prompt)],
        reasoning_effort=args.reasoning_effort,
    )
    encoded = tokenizer.encode_chat_completion(req)
    prompt_ids = encoded.tokens
    print(f"Prompt tokens: {len(prompt_ids)} (reasoning_effort={args.reasoning_effort})\n---")

    cache = model.make_cache()
    idx_cache = model.make_indexer_caches()

    # Prefill
    t0 = time.time()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(inp, cache=cache, indexer_caches=idx_cache)
    y = sample_next_token_mx(logits[0, -1], args.temperature, args.min_p)
    mx.async_eval(y)

    eos_id = tokenizer.instruct_tokenizer.tokenizer.eos_id
    generated = []

    # Pipelined decode loop: kick off GPU step t+1 before syncing & printing token t
    first_tok_ready = False
    t_dec = None

    for step in range(args.max_tokens):
        # Launch next GPU step asynchronously while CPU decodes current token
        next_inp = y.reshape(1, 1)
        next_logits = model(next_inp, cache=cache, indexer_caches=idx_cache)
        next_y = sample_next_token_mx(
            next_logits[0, -1], args.temperature, args.min_p
        )
        mx.async_eval(next_y)

        # Synchronize current token `y`
        tok_id = int(y.item())
        if not first_tok_ready:
            prefill_s = time.time() - t0
            prefill_tps = len(prompt_ids) / max(prefill_s, 1e-6)
            t_dec = time.time()
            first_tok_ready = True

        if tok_id == eos_id:
            break
        generated.append(tok_id)
        print(tokenizer.decode([tok_id]), end="", flush=True)
        y = next_y

    dec_s = time.time() - (t_dec or t0)
    dec_tps = len(generated) / max(dec_s, 1e-6)
    print(
        f"\n---\nPrefill: {prefill_tps:.1f} tok/s ({prefill_s:.2f}s) | "
        f"Decode: {dec_tps:.1f} tok/s ({len(generated)} tokens in {dec_s:.2f}s) | "
        f"Peak Metal RAM: {mx.get_peak_memory() / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
