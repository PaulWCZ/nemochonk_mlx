"""Convert ONLY the Mistral 5 MTP speculative head (`mtp_*`, 2,081 tensors) from a raw HF
checkpoint into `<dst>/mtp.safetensors` + `<dst>/mtp_config.json` (~1.3 GB in q3-mixed, ~10s).

Avoids re-converting the 43 GB main model weights.
"""

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.convert_nemochonk import (
    MmapSafetensorsReader,
    _repack_mxfp4_u8_to_u32,
    _requantize_experts_mxfp4_to_q3,
)

SKIP_QUANT_SUFFIXES = (
    ".gate.weight",
    ".wk_weights_proj.weight",
)


def _map_mtp_direct(src_key: str) -> str | None:
    if not src_key.startswith("mtp_") or src_key.endswith(".qscale_weight"):
        return None
    if src_key == "mtp_linear.weight":
        return "eagle_linear.weight"
    if src_key == "mtp_norm.weight":
        return "norm.weight"
    if src_key == "mtp_norm_e.weight":
        return "norm_e.weight"
    if src_key == "mtp_norm_h.weight":
        return "norm_h.weight"

    if not src_key.startswith("mtp_layers.0."):
        return None
    rest = src_key.removeprefix("mtp_layers.0.")
    if rest.startswith("attention_norm."):
        return "layer.input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "layer.post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "layer.mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest.startswith("attention."):
        return "layer.self_attn." + rest.removeprefix("attention.")
    if rest.startswith(
        ("gate.", "router_biases", "routed_expert_", "shared_experts.", "experts.")
    ):
        return f"layer.mlp.{rest}"
    return None


def _quant_and_store(
    out: Dict[str, mx.array],
    key: str,
    tensor: mx.array,
    do_quant: bool,
    bits: int,
    group_size: int,
    qmode: str = "affine",
) -> None:
    should_q = (
        do_quant
        and key.endswith(".weight")
        and tensor.ndim == 2
        and not key.endswith(SKIP_QUANT_SUFFIXES)
        and "norm" not in key
        and (tensor.shape[-1] % group_size) == 0
    )
    if should_q:
        base = key.removesuffix(".weight")
        res = mx.quantize(tensor, group_size=group_size, bits=bits, mode=qmode)
        if len(res) == 3:
            qw, qs, qb = res
            mx.eval(qw, qs, qb)
            out[f"{base}.weight"] = qw
            out[f"{base}.scales"] = qs
            out[f"{base}.biases"] = qb
        else:
            qw, qs = res
            mx.eval(qw, qs)
            out[f"{base}.weight"] = qw
            out[f"{base}.scales"] = qs
    else:
        mx.eval(tensor)
        out[key] = tensor


def convert_mtp(src_dir: Path, dst_dir: Path, mode: str = "q3-mixed") -> None:
    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)

    weight_map = json.loads(
        (src_dir / "consolidated.safetensors.index.json").read_text()
    )["weight_map"]

    if mode == "q3-mixed":
        qcfg = {
            "preset": "q3-mixed",
            "expert_bits": 3,
            "expert_group_size": 64,
            "non_expert_bits": 4,
            "non_expert_group_size": 64,
            "non_expert_mode": "affine",
        }
    elif mode == "mxfp4-mxfp8":
        qcfg = {
            "preset": "mxfp4",
            "non_expert_bits": 8,
            "non_expert_group_size": 32,
            "non_expert_mode": "mxfp8",
        }
    else:
        qcfg = {"preset": "mxfp4", "non_expert_bits": None}

    handles: Dict[str, MmapSafetensorsReader] = {}

    def get_mx(k: str) -> mx.array:
        fn = weight_map[k]
        if fn not in handles:
            handles[fn] = MmapSafetensorsReader(src_dir / fn)
        return handles[fn].get_mlx(k)

    def get_np(k: str) -> np.ndarray:
        fn = weight_map[k]
        if fn not in handles:
            handles[fn] = MmapSafetensorsReader(src_dir / fn)
        return handles[fn].get_numpy(k)

    qkv_parts: Dict[str, str] = {}
    idx_parts: Dict[str, str] = {}
    direct: Dict[str, str] = {}
    experts: Dict[str, Dict[int, Dict[str, str]]] = {
        "w1": defaultdict(dict),
        "w2": defaultdict(dict),
    }

    for src_k in weight_map:
        mk = _map_mtp_direct(src_k)
        if mk is None:
            continue
        if ".experts." in mk:
            # layer.mlp.experts.<e>.<w1|w2>.<weight|weight_scale>
            parts = mk.split(".")
            experts[parts[4]][int(parts[3])][parts[5]] = src_k
        elif mk in (
            "layer.self_attn.wq.weight",
            "layer.self_attn.wk.weight",
            "layer.self_attn.wv.weight",
        ):
            qkv_parts[mk.split(".")[2]] = src_k
        elif mk in (
            "layer.self_attn.indexer.wk.weight",
            "layer.self_attn.indexer.weights_proj.weight",
        ):
            idx_parts[mk.split(".")[3]] = src_k
        else:
            direct[mk] = src_k

    out: Dict[str, mx.array] = {}
    do_q = qcfg.get("non_expert_bits") is not None
    ne_bits = qcfg.get("non_expert_bits", 4)
    ne_gs = qcfg.get("non_expert_group_size", 64)
    ne_mode = qcfg.get("non_expert_mode", "affine")

    print(f"[MTP] Converting {len(direct)} direct tensors + fused QKV/indexer (mode={mode})...")
    for mk, src_k in sorted(direct.items()):
        _quant_and_store(out, mk, get_mx(src_k), do_q, ne_bits, ne_gs, ne_mode)

    fused_qkv = mx.concatenate([get_mx(qkv_parts[n]) for n in ("wq", "wk", "wv")], axis=0)
    _quant_and_store(out, "layer.self_attn.qkv_proj.weight", fused_qkv, do_q, ne_bits, ne_gs, ne_mode)

    fused_idx = mx.concatenate([get_mx(idx_parts["wk"]), get_mx(idx_parts["weights_proj"])], axis=0)
    _quant_and_store(out, "layer.self_attn.indexer.wk_weights_proj.weight", fused_idx, do_q, ne_bits, ne_gs, ne_mode)

    print("[MTP] Converting 512 routed experts (w1 & w2)...")
    for proj in ("w1", "w2"):
        exp_map = experts[proj]
        n_exp = len(exp_map)
        w_list = [get_np(exp_map[e]["weight"]) for e in range(n_exp)]
        s_list = [get_np(exp_map[e]["weight_scale"]) for e in range(n_exp)]
        base = f"layer.mlp.experts.{proj}"
        if mode == "q3-mixed":
            qw, qs, qb = _requantize_experts_mxfp4_to_q3(
                w_list, s_list, bits=3, group_size=64, batch_size=32
            )
            out[f"{base}.weight"] = qw
            out[f"{base}.scales"] = qs
            out[f"{base}.biases"] = qb
        else:
            w_u32 = _repack_mxfp4_u8_to_u32(np.stack(w_list, axis=0))
            s_mx = mx.array(np.ascontiguousarray(np.stack(s_list, axis=0), dtype=np.uint8))
            mx.eval(w_u32, s_mx)
            out[f"{base}.weight"] = w_u32
            out[f"{base}.scales"] = s_mx

        del w_list, s_list

    out_path = dst_dir / "mtp.safetensors"
    mx.save_safetensors(str(out_path), out)
    (dst_dir / "mtp_config.json").write_text(json.dumps(qcfg, indent=2))
    size_gb = out_path.stat().st_size / 1e9
    gc.collect()
    for h in handles.values():
        h.close()
    mx.clear_cache()
    print(f"[MTP] Done in {time.time() - t0:.1f}s! Saved {out_path} ({size_gb:.2f} GB)")


def main():
    parser = argparse.ArgumentParser(description="Convert Mistral 5 MTP head to MLX")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--mode", choices=["q3-mixed", "mxfp4-mxfp8", "mxfp4"], default="q3-mixed")
    args = parser.parse_args()
    convert_mtp(args.src, args.dst, args.mode)


if __name__ == "__main__":
    main()
