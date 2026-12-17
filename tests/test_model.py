"""Tests unitaires et de cohérence numérique pour NemoChonk MLX."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from nemochonk_mlx.config import ModelArgs, blocks_of_sublayers
from nemochonk_mlx.model import (
    MistralLatentMoE,
    Model,
    WideResidualConnection,
    clamped_relu2,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _mini_args(index_topk: int = 16) -> ModelArgs:
    """Mini-modèle aux mêmes mécanismes (GDP H=3 + DSA + Dense + Shortcut MoE)."""
    return ModelArgs(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=256,
        rms_norm_eps=1e-5,
        hybrid_layer_pattern="M-M*EM",
        activation_tanh_clamp_scale=16.0,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        index_topk=index_topk,
        index_n_heads=4,
        index_head_dim=32,
        indexer_norm_eps=1e-6,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_latent_size=64,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        use_load_balancing_bias=True,
        router_bias_space="score",
    )


def test_real_params_json_parsing():
    params_path = PROJECT_ROOT / "reference" / "params.json"
    params = json.loads(params_path.read_text())
    args = ModelArgs.from_mistral_params(params)
    specs = args.get_layer_specs()

    assert len(params["hybrid_layer_pattern"]) == 72
    assert len(specs) == 40
    assert sum(s.is_linear_attention for s in specs) == 32
    assert sum(not s.is_linear_attention for s in specs) == 8
    assert sum(s.has_indexer for s in specs) == 8
    assert sum(s.is_moe for s in specs) == 28
    assert sum(s.ffn_type == "dense" for s in specs) == 4
    assert sum(s.ffn_type == "none" for s in specs) == 8


def test_clamped_relu2_reference():
    x = mx.array([-5.0, 0.0, 2.0, 100.0], dtype=mx.float32)
    y = clamped_relu2(x, clamp_scale=16.0)
    mx.eval(y)
    # x=-5 -> 0, x=0 -> 0, x=100 -> (16 * tanh(100/16))^2 ~ 255.996
    assert abs(y[0].item()) < 1e-6
    assert abs(y[1].item()) < 1e-6
    expected_2 = (16.0 * np.tanh(2.0 / 16.0)) ** 2
    expected_100 = (16.0 * np.tanh(100.0 / 16.0)) ** 2
    assert abs(y[2].item() - expected_2) < 1e-4
    assert abs(y[3].item() - expected_100) < 1e-3


def test_wide_residual_read_write():
    conn = WideResidualConnection(num_residuals=3, max_forget=0.1)
    conn.read_logit = mx.array([0.0, 1.0, -1.0])
    conn.write_logit = mx.array([0.0, 0.5, -0.5])
    conn.retention_logit = mx.array([0.0, 2.0, -2.0])

    streams = mx.ones((1, 2, 3, 8), dtype=mx.float32)
    update = mx.full((1, 2, 8), 2.0, dtype=mx.float32)

    out = conn(streams)
    new_streams = conn.write(streams, update)
    mx.eval(out, new_streams)

    assert out.shape == (1, 2, 8)
    assert new_streams.shape == (1, 2, 3, 8)
    # Check stream 0: write=2*0.5=1.0, retention=1-0.1*0.5=0.95 -> 0.95*1 + 1.0*2 = 2.95
    assert abs(new_streams[0, 0, 0, 0].item() - 2.95) < 1e-5


def test_prefill_vs_step_decode_parity_dense_dsa():
    """Vérifie que prefill complet == decode token-par-token (GDP H=3 + DSA dense + MoE)."""
    mx.random.seed(42)
    args = _mini_args(index_topk=32)  # S=8 <= 32 -> dense DSA
    model = Model(args)
    mx.eval(model.parameters())

    tokens = mx.array([[1, 5, 12, 3, 99, 42, 7, 18]], dtype=mx.int32)

    # 1) Full prefill in one shot
    logits_full = model(tokens)
    mx.eval(logits_full)

    # 2) Token-by-token decode with hybrid cache
    cache = model.make_cache()
    idx_cache = model.make_indexer_caches()
    step_logits = []
    for t in range(tokens.shape[1]):
        lt = model(tokens[:, t : t + 1], cache=cache, indexer_caches=idx_cache)
        mx.eval(lt)
        step_logits.append(lt)
    logits_step = mx.concatenate(step_logits, axis=1)
    mx.eval(logits_step)

    max_diff = mx.max(mx.abs(logits_full - logits_step)).item()
    assert max_diff < 1e-3, f"Prefill vs decode mismatch: max_diff={max_diff}"


def test_prefill_vs_step_decode_parity_sparse_dsa():
    """Vérifie le chemin DSA sparse (S > topk) : prefill vs decode incrémental."""
    mx.random.seed(123)
    args = _mini_args(index_topk=4)  # S=10 > 4 -> active le top-k indexer !
    model = Model(args)
    mx.eval(model.parameters())

    tokens = mx.array([[2, 4, 6, 8, 10, 12, 14, 16, 18, 20]], dtype=mx.int32)

    logits_full = model(tokens)
    mx.eval(logits_full)

    cache = model.make_cache()
    idx_cache = model.make_indexer_caches()
    # Prefill first 6 tokens, then decode 4 tokens one-by-one
    l_pre = model(tokens[:, :6], cache=cache, indexer_caches=idx_cache)
    mx.eval(l_pre)
    parts = [l_pre]
    for t in range(6, tokens.shape[1]):
        lt = model(tokens[:, t : t + 1], cache=cache, indexer_caches=idx_cache)
        mx.eval(lt)
        parts.append(lt)
    logits_inc = mx.concatenate(parts, axis=1)
    mx.eval(logits_inc)

    max_diff = mx.max(mx.abs(logits_full - logits_inc)).item()
    assert max_diff < 1e-3, f"Sparse DSA prefill vs incremental mismatch: max_diff={max_diff}"


def test_quantized_moe_mxfp4_and_3bit():
    """Vérifie que SwitchClampedReLU2MLP tourne en MXFP4 (4-bit/32) et en 3-bit affine."""
    mx.random.seed(7)
    args = _mini_args()

    # 1) MXFP4 on routed experts
    model_mxfp4 = Model(args)
    nn.quantize(
        model_mxfp4,
        group_size=32,
        bits=4,
        mode="mxfp4",
        class_predicate=lambda p, m: ".experts." in p and hasattr(m, "to_quantized"),
    )
    tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    out_mxfp4 = model_mxfp4(tokens)
    mx.eval(out_mxfp4)
    assert out_mxfp4.shape == (1, 4, args.vocab_size)
    assert not mx.any(mx.isnan(out_mxfp4)).item()

    # 2) Mixed 3-bit experts + 4-bit linears (target config for 64 GB Mac)
    model_q3 = Model(args)
    nn.quantize(
        model_q3,
        group_size=64,
        bits=3,
        mode="affine",
        class_predicate=lambda p, m: ".experts." in p and hasattr(m, "to_quantized"),
    )
    nn.quantize(
        model_q3,
        group_size=64,
        bits=4,
        mode="affine",
        class_predicate=lambda p, m: ".experts." not in p
        and not p.endswith(".gate")
        and hasattr(m, "to_quantized")
        and getattr(m, "weight", None) is not None
        and m.weight.shape[-1] % 64 == 0,
    )
    out_q3 = model_q3(tokens)
    mx.eval(out_q3)
    assert out_q3.shape == (1, 4, args.vocab_size)
    assert not mx.any(mx.isnan(out_q3)).item()


def test_all_60861_hf_keys_mapped_cleanly():
    """Vérifie que 100% des clés du vrai checkpoint HF sont mappées ou explicitement ignorées."""
    from nemochonk_mlx.weights import map_mistral_key

    params = json.loads((PROJECT_ROOT / "reference" / "params.json").read_text())
    specs_dict = json.loads(
        (PROJECT_ROOT / "reference" / "tensor_specs.json").read_text()
    )
    sublayer_blocks = blocks_of_sublayers(params["hybrid_layer_pattern"])

    mapped_direct = set()
    expert_tensors = 0
    conv_tensors = 0
    skipped = 0

    for k in specs_dict:
        mk = map_mistral_key(k, sublayer_blocks)
        if mk is None:
            skipped += 1
        elif ".experts." in mk:
            expert_tensors += 1
        elif mk.endswith(("_conv1d.weight",)):
            conv_tensors += 1
        else:
            mapped_direct.add(mk)

    # 28 MoE layers * 512 experts * 4 tensors (w1, w1_scale, w2, w2_scale) = 57344
    assert expert_tensors == 28 * 512 * 4, f"Unexpected expert_tensors={expert_tensors}"
    # 32 GDP layers * 3 conv1d (q, k, v) = 96
    assert conv_tensors == 32 * 3, f"Unexpected conv_tensors={conv_tensors}"
    # Check that no unmapped Mistral-specific prefixes leaked
    for mk in mapped_direct:
        assert not mk.startswith("layers."), f"Unmapped key: {mk}"
        assert ".ffn.ffn." not in mk, f"Unmapped ffn key: {mk}"
        assert ".attention_connection." not in mk, f"Unmapped conn key: {mk}"

