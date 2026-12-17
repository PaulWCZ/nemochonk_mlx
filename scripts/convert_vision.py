"""Convert ONLY the Mistral 5 Pixtral Vision Tower (276 tensors) from a raw HF
checkpoint into `<dst>/vision.safetensors` + `<dst>/vision_config.json` (~1.0 GB in 4-bit).

Avoids re-converting the 43 GB main model weights.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.convert_nemochonk import MmapSafetensorsReader

VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


def convert_vision(src_dir: Path, dst_dir: Path, bits: int = 4, group_size: int = 64) -> None:
    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)

    params = json.loads((src_dir / "params.json").read_text())
    vis_cfg = dict(params.get("vision_encoder", {}))
    vis_cfg["text_hidden_size"] = params.get("dim", 3072)
    vis_cfg["rms_norm_eps"] = 1e-5
    if bits > 0:
        vis_cfg["quant_bits"] = bits
        vis_cfg["quant_group_size"] = group_size
        vis_cfg["quant_mode"] = "affine"

    weight_map = json.loads(
        (src_dir / "consolidated.safetensors.index.json").read_text()
    )["weight_map"]

    vis_keys = sorted(k for k in weight_map if k.startswith(VISION_PREFIXES))
    print(f"[Vision] Converting {len(vis_keys)} tensors (bits={bits}, gs={group_size})...")

    handles: Dict[str, MmapSafetensorsReader] = {}

    def get_mx(k: str) -> mx.array:
        fn = weight_map[k]
        if fn not in handles:
            handles[fn] = MmapSafetensorsReader(src_dir / fn)
        return handles[fn].get_mlx(k)

    out: Dict[str, mx.array] = {}
    for k in vis_keys:
        t = get_mx(k)
        if k == "vision_encoder.patch_conv.weight":
            # PyTorch Conv2d [out_c, in_c, kH, kW] -> MLX Conv2d [out_c, kH, kW, in_c]
            t = t.transpose(0, 2, 3, 1)
            mx.eval(t)
            out[k] = t
        elif bits > 0 and k.endswith(".weight") and t.ndim == 2 and (t.shape[-1] % group_size == 0):
            base = k.removesuffix(".weight")
            qw, qs, qb = mx.quantize(t, group_size=group_size, bits=bits, mode="affine")
            mx.eval(qw, qs, qb)
            out[f"{base}.weight"] = qw
            out[f"{base}.scales"] = qs
            out[f"{base}.biases"] = qb
        else:
            mx.eval(t)
            out[k] = t

    out_path = dst_dir / "vision.safetensors"
    mx.save_safetensors(str(out_path), out)
    (dst_dir / "vision_config.json").write_text(json.dumps(vis_cfg, indent=2))
    size_gb = out_path.stat().st_size / 1e9

    gc.collect()
    for h in handles.values():
        h.close()
    mx.clear_cache()
    print(f"[Vision] Done in {time.time() - t0:.1f}s! Saved {out_path} ({size_gb:.2f} GB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Mistral 5 Pixtral Vision Tower to MLX")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=4, help="Quantization bits (0 for BF16, 4 or 8)")
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()
    convert_vision(args.src, args.dst, bits=args.bits, group_size=args.group_size)


if __name__ == "__main__":
    main()
