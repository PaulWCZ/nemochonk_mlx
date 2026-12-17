"""Tests de bout en bout du convertisseur streaming (Mistral MXFP4 -> MLX mxfp4 / q3-mixed)."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file

from nemochonk_mlx.loader import load_model
from scripts.convert_nemochonk import convert_checkpoint


def _make_fake_mistral_checkpoint(src_dir: Path) -> None:
    """Crée un mini-checkpoint safetensors au format EXACT de Mistral 5 Nano."""
    src_dir.mkdir(parents=True, exist_ok=True)
    # Pattern: sublayers 0(M), 1(-), 2(*), 3(E) -> 2 blocks:
    # block 0: GDP (sublayer 0) + Dense FFN (sublayer 1)
    # block 1: DSA (sublayer 2) + Shortcut MoE (sublayer 3)
    params = {
        "dim": 64,
        "n_layers": 4,
        "head_dim": 32,
        "hidden_dim": 128,
        "n_heads": 4,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 128,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "hybrid_layer_pattern": "M-*E",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "dsa": {
            "topk": 16,
            "n_heads": 4,
            "head_dim": 32,
            "norm_eps": 1e-6,
            "sharing": "off,off,full,off",
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 64,
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"lower_bound": None},
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
    }
    (src_dir / "params.json").write_text(json.dumps(params, indent=2))

    rng = np.random.default_rng(0)

    def f16(shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float16)

    def f32(shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    def mxfp4_weight(out_dim: int, in_dim: int):
        # Packed uint8 [out_dim, in_dim // 2] + E8M0 uint8 [out_dim, in_dim // 32]
        w_u8 = rng.integers(0, 256, size=(out_dim, in_dim // 2), dtype=np.uint8)
        s_u8 = np.full((out_dim, in_dim // 32), 124, dtype=np.uint8)  # 2^-3 = 0.125
        return w_u8, s_u8

    tensors = {
        "tok_embeddings.weight": f16((128, 64)),
        "wide_residual_readout.read_logit": f32((3,)),
        "norm.weight": np.ones((64,), dtype=np.float16),
        "output.weight": f16((128, 64)),
        # Ignored MTP & qscale_weight tensors
        "mtp_0.layers.0.norm.weight": np.ones((64,), dtype=np.float16),
        # --- Sublayer 0: GDP (block 0) ---
        "layers.0.attention_norm.weight": np.ones((64,), dtype=np.float16),
        "layers.0.attention_connection.reader.read_logit": f32((3,)),
        "layers.0.attention_connection.writer.write_logit": f32((3,)),
        "layers.0.attention_connection.writer.discount.retention_logit": f32((3,)),
        "layers.0.attention.wq.weight": f16((64, 64)),
        "layers.0.attention.wk.weight": f16((192, 64)),
        "layers.0.attention.wv.weight": f16((96, 64)),
        "layers.0.attention.wo_gate.weight": f16((32, 64)),
        "layers.0.attention.wo.weight": f16((64, 32)),
        "layers.0.attention.w_decay.weight": f16((2, 64)),
        "layers.0.attention.w_beta.weight": f16((6, 64)),
        "layers.0.attention.q_conv1d.weight": f16((64, 4)),
        "layers.0.attention.k_conv1d.weight": f16((192, 4)),
        "layers.0.attention.v_conv1d.weight": f16((96, 4)),
        "layers.0.attention.o_norm.weight": np.ones((32,), dtype=np.float16),
        "layers.0.attention.decay.A_log": f32((2,)),
        "layers.0.attention.decay.dt_bias": f32((2,)),
        # --- Sublayer 1: Dense FFN (block 0) ---
        "layers.1.ffn_norm.weight": np.ones((64,), dtype=np.float16),
        "layers.1.ffn_connection.reader.read_logit": f32((3,)),
        "layers.1.ffn_connection.writer.write_logit": f32((3,)),
        "layers.1.ffn_connection.writer.discount.retention_logit": f32((3,)),
        "layers.1.ffn.ffn.w1.weight": f16((128, 64)),
        "layers.1.ffn.ffn.w1.qscale_weight": f32((128, 2)),
        "layers.1.ffn.ffn.w2.weight": f16((64, 128)),
        "layers.1.ffn.ffn.w2.qscale_weight": f32((64, 4)),
        # --- Sublayer 2: DSA Sparse MQA (block 1) ---
        "layers.2.attention_norm.weight": np.ones((64,), dtype=np.float16),
        "layers.2.attention_connection.reader.read_logit": f32((3,)),
        "layers.2.attention_connection.writer.write_logit": f32((3,)),
        "layers.2.attention_connection.writer.discount.retention_logit": f32((3,)),
        "layers.2.attention.wq.weight": f16((128, 64)),
        "layers.2.attention.wk.weight": f16((32, 64)),
        "layers.2.attention.wv.weight": f16((32, 64)),
        "layers.2.attention.wo.weight": f16((64, 128)),
        "layers.2.attention.indexer.q_input_norm.weight": np.ones((64,), dtype=np.float16),
        "layers.2.attention.indexer.q_input_norm.bias": np.zeros((64,), dtype=np.float16),
        "layers.2.attention.indexer.wq_b.weight": f16((128, 64)),
        "layers.2.attention.indexer.wk.weight": f16((32, 64)),
        "layers.2.attention.indexer.weights_proj.weight": f16((4, 64)),
        "layers.2.attention.indexer.k_norm.weight": np.ones((32,), dtype=np.float16),
        "layers.2.attention.indexer.k_norm.bias": np.zeros((32,), dtype=np.float16),
        # --- Sublayer 3: Shortcut MoE (block 1) ---
        "layers.3.ffn_norm.weight": np.ones((64,), dtype=np.float16),
        "layers.3.ffn_connection.reader.read_logit": f32((3,)),
        "layers.3.ffn_connection.writer.write_logit": f32((3,)),
        "layers.3.ffn_connection.writer.discount.retention_logit": f32((3,)),
        "layers.3.shortcut_moe_pre_norm.weight": np.ones((64,), dtype=np.float16),
        "layers.3.shortcut_moe_reader.read_logit": f32((3,)),
        "layers.3.gate.weight": f16((4, 64)),
        "layers.3.router_biases": f32((4,)),
        "layers.3.routed_expert_down_proj.weight": f16((64, 64)),
        "layers.3.routed_expert_norm.weight": np.ones((64,), dtype=np.float16),
        "layers.3.routed_expert_up_proj.weight": f16((64, 64)),
        "layers.3.shared_experts.w1.weight": f16((64, 64)),
        "layers.3.shared_experts.w2.weight": f16((64, 64)),
    }

    for e in range(4):
        w1, s1 = mxfp4_weight(64, 64)
        w2, s2 = mxfp4_weight(64, 64)
        tensors[f"layers.3.experts.{e}.w1.weight"] = w1
        tensors[f"layers.3.experts.{e}.w1.weight_scale"] = s1
        tensors[f"layers.3.experts.{e}.w2.weight"] = w2
        tensors[f"layers.3.experts.{e}.w2.weight_scale"] = s2

    save_file(tensors, str(src_dir / "consolidated-00001-of-00001.safetensors"))


def test_convert_and_load_all_modes(tmp_path: Path):
    src = tmp_path / "hf_src"
    _make_fake_mistral_checkpoint(src)

    tokens = mx.array([[1, 7, 13, 42, 9]], dtype=mx.int32)
    outputs = {}

    for mode in ("mxfp4", "mxfp4-mxfp8", "mxfp4-q4", "q3-mixed"):
        dst = tmp_path / f"mlx_{mode}"
        convert_checkpoint(src_dir=src, dst_dir=dst, mode=mode)

        model, args = load_model(dst)
        logits_full = model(tokens)
        mx.eval(logits_full)
        assert logits_full.shape == (1, 5, 128)
        assert not mx.any(mx.isnan(logits_full)).item()

        # Verify incremental decode parity on the converted & loaded model
        cache = model.make_cache()
        idx_cache = model.make_indexer_caches()
        step_parts = []
        for t in range(tokens.shape[1]):
            lt = model(tokens[:, t : t + 1], cache=cache, indexer_caches=idx_cache)
            mx.eval(lt)
            step_parts.append(lt)
        logits_step = mx.concatenate(step_parts, axis=1)
        mx.eval(logits_step)
        diff = mx.max(mx.abs(logits_full - logits_step)).item()
        assert diff < 1e-2, f"mode={mode}: prefill vs step diff={diff}"
        outputs[mode] = logits_full

    # mxfp4 vs q3-mixed should be reasonably close (same underlying weights)
    rel = mx.mean(mx.abs(outputs["mxfp4"] - outputs["q3-mixed"])).item()
    assert rel < 0.1, f"Unexpectedly large quantization drift: mean_abs={rel}"
