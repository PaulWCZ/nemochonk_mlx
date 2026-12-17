"""CLI inference runner for NemoChonk-Nano-95B-A7B-Preview (backed by NemoChonkEngine)."""

import argparse
from pathlib import Path

from nemochonk_mlx.engine import NemoChonkEngine, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with NemoChonk MLX")
    parser.add_argument("--model", type=Path, required=True, help="Converted MLX model dir")
    parser.add_argument(
        "--prompt",
        type=str,
        default="How many prime numbers are there below 100? Answer concisely.",
    )
    parser.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="high")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.005)
    parser.add_argument("--image", type=Path, default=None, help="Optional image path for multimodal vision input")
    parser.add_argument("--hide-thinking", action="store_true", help="Hide [THINK] reasoning output")
    parser.add_argument("--no-mtp", action="store_true", help="Disable MTP speculative decoding")
    parser.add_argument("--mtp-depth", type=int, default=None, help="MTP draft depth (default: auto by Apple Silicon tier)")
    parser.add_argument("--kv-bits", type=int, default=8, help="DSA KV cache bits (8 or 0 for BF16)")
    args = parser.parse_args()

    print(f"Loading model from {args.model}...")
    engine = NemoChonkEngine(
        args.model,
        use_mtp=not args.no_mtp,
        mtp_depth=args.mtp_depth,
        kv_bits=args.kv_bits if args.kv_bits > 0 else None,
    )
    mtp_tag = f"MTP depth={engine.mtp_depth}" if engine.mtp_active else "MTP off"
    vis_tag = "Vision on" if engine.vision_active else "Vision off"
    print(
        f"Loaded & warmed up in {engine.load_seconds:.1f}s | {mtp_tag} | {vis_tag} | "
        f"Metal active: {engine.active_gb:.2f} GB"
    )

    params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    if args.image is not None:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_path", "path": str(args.image)},
                {"type": "text", "text": args.prompt},
            ],
        }]
    else:
        messages = [{"role": "user", "content": args.prompt}]

    in_think = False
    prefill_tps = 0.0
    for ev in engine.stream_chat(messages, params=params):
        if ev.kind == "prefill":
            prefill_tps = ev.prefill_tps
            print(f"Prompt: {ev.prompt_tokens} tok ({ev.prefill_tps:.1f} tok/s)\n---")
        elif ev.kind == "thinking":
            if not args.hide_thinking:
                if not in_think:
                    print("[THINK] ", end="", flush=True)
                    in_think = True
                print(ev.text, end="", flush=True)
        elif ev.kind == "text":
            if in_think:
                print("\n[/THINK]\n", flush=True)
                in_think = False
            print(ev.text, end="", flush=True)
        elif ev.kind == "done":
            mtp_info = (
                f" | MTP: {ev.mtp_tokens_per_step:.2f} tok/step ({ev.mtp_accept_rate * 100:.1f}% draft accept)"
                if ev.mtp_enabled
                else ""
            )
            print(
                f"\n---\nPrefill: {prefill_tps:.1f} tok/s | "
                f"Decode: {ev.decode_tps:.1f} tok/s ({ev.completion_tokens} tokens){mtp_info} | "
                f"Peak Metal RAM: {ev.peak_gb:.2f} GB"
            )
        elif ev.kind == "error":
            print(f"\nError: {ev.error}")

    engine.shutdown()


if __name__ == "__main__":
    main()
