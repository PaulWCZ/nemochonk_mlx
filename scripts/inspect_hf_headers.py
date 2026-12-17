"""Inspecte les headers JSON des shards safetensors sur Hugging Face via HTTP Range
(sans télécharger les 63 Go de poids) afin de vérifier les shapes et dtypes exacts.
"""

import json
import struct
import urllib.request
from collections import Counter

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
SHARDS = [
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
]


def fetch_header(shard: str) -> dict:
    url = f"https://huggingface.co/{REPO}/resolve/main/{shard}"
    req = urllib.request.Request(url, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(req) as resp:
        header_len = struct.unpack("<Q", resp.read(8))[0]
    req = urllib.request.Request(
        url, headers={"Range": f"bytes=8-{8 + header_len - 1}"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read(header_len).decode("utf-8"))


def main():
    all_tensors = {}
    dtype_bytes = Counter()
    dtype_counts = Counter()

    for shard in SHARDS:
        hdr = fetch_header(shard)
        hdr.pop("__metadata__", None)
        print(f"=== {shard}: {len(hdr)} tensors ===")
        for k, v in hdr.items():
            all_tensors[k] = v
            nbytes = v["data_offsets"][1] - v["data_offsets"][0]
            dtype_bytes[v["dtype"]] += nbytes
            dtype_counts[v["dtype"]] += 1

    print("\n--- Répartition par dtype ---")
    total_bytes = sum(dtype_bytes.values())
    for dt, b in dtype_bytes.most_common():
        print(f"  {dt:8s}: {dtype_counts[dt]:6d} tensors | {b / 1e9:6.2f} GB ({100*b/total_bytes:5.1f}%)")
    print(f"  TOTAL   : {sum(dtype_counts.values()):6d} tensors | {total_bytes / 1e9:6.2f} GB")

    # Détail des catégories clés
    categories = Counter()
    for k, v in all_tensors.items():
        nbytes = v["data_offsets"][1] - v["data_offsets"][0]
        if k.startswith("mm_embeddings.vision") or k.startswith("mm_embeddings.patch") or k.startswith("mm_embeddings.pre_mm"):
            cat = "vision_encoder"
        elif k.startswith("mtp_"):
            cat = "mtp_heads"
        elif ".experts." in k:
            cat = "routed_experts_mxfp4"
        elif k in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight", "output.weight"):
            cat = "embeddings_and_lm_head"
        elif ".shared_experts." in k or ".ffn.ffn." in k:
            cat = "shared_and_dense_ffn"
        elif ".attention." in k:
            cat = "attention_gdp_and_dsa"
        else:
            cat = "other_norms_routers_proj"
        categories[cat] += nbytes

    print("\n--- Répartition mémoire par composant ---")
    for cat, b in categories.most_common():
        print(f"  {cat:28s}: {b / 1e9:6.2f} GB ({100*b/total_bytes:5.1f}%)")

    # Exemples de shapes/dtypes pour couches types (0=GDP, 1=Dense FFN, 5=DSA+MoE)
    print("\n--- Exemples de tenseurs (shapes & dtypes) ---")
    samples = [
        "tok_embeddings.weight",
        "mm_embeddings.tok_embeddings.weight",
        "wide_residual_readout.read_logit",
        "norm.weight",
        "output.weight",
        "layers.0.attention.wq.weight",
        "layers.0.attention.wk.weight",
        "layers.0.attention.wv.weight",
        "layers.0.attention.wo_gate.weight",
        "layers.0.attention.wo.weight",
        "layers.0.attention.w_decay.weight",
        "layers.0.attention.w_beta.weight",
        "layers.0.attention.q_conv1d.weight",
        "layers.0.attention.k_conv1d.weight",
        "layers.0.attention.v_conv1d.weight",
        "layers.0.attention.o_norm.weight",
        "layers.0.attention.decay.A_log",
        "layers.0.attention.decay.dt_bias",
        "layers.1.ffn.ffn.w1.weight",
        "layers.1.ffn.ffn.w1.qscale_weight",
        "layers.5.attention.wq.weight",
        "layers.5.attention.wk.weight",
        "layers.5.attention.wv.weight",
        "layers.5.attention.wo.weight",
        "layers.5.attention.indexer.wq_b.weight",
        "layers.5.attention.indexer.wq_b.qscale_weight",
        "layers.5.attention.indexer.wk.weight",
        "layers.5.attention.indexer.weights_proj.weight",
        "layers.5.attention.indexer.q_input_norm.weight",
        "layers.5.attention.indexer.k_norm.weight",
        "layers.5.gate.weight",
        "layers.5.router_biases",
        "layers.5.routed_expert_down_proj.weight",
        "layers.5.routed_expert_norm.weight",
        "layers.5.routed_expert_up_proj.weight",
        "layers.5.experts.0.w1.weight",
        "layers.5.experts.0.w1.weight_scale",
        "layers.5.experts.0.w2.weight",
        "layers.5.experts.0.w2.weight_scale",
        "layers.5.shared_experts.w1.weight",
        "layers.5.shared_experts.w2.weight",
    ]
    for s in samples:
        if s in all_tensors:
            t = all_tensors[s]
            print(f"  {s:48s}: {t['dtype']:6s} {t['shape']}")

    with open("/Users/paulwitczak/Documents/Projets/NemoChonk_MLX/reference/tensor_specs.json", "w") as f:
        json.dump(all_tensors, f)
    print("\nSaved full tensor specs to reference/tensor_specs.json")


if __name__ == "__main__":
    main()
