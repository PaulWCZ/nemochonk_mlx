"""Multi-Token Prediction (MTP) drafter for Mistral 5 Nano (NemoChonk-95B-A7B).

Implements the exact single-layer sequential MTP head from Mistral's reference vLLM fork:
- Shares `embed_tokens` and `lm_head` with the target model (zero duplicate vocab memory)
- Megatron norm strategy: `norm_e(embed(tok))` + `norm_h(hidden)` -> `eagle_linear` (6144 -> 3072)
- 1 decoder block: NoPE Sparse MQA (with DSA Lightning Indexer) + Shortcut Latent MoE (512 experts)
- Single residual stream (no wide residuals) -> `norm` -> target `lm_head`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache

from .config import ModelArgs
from .kernels import moe_route_compiled
from .model import (
    ClampedReLU2FeedForward,
    MistralSparseMQAAttention,
    SwitchClampedReLU2MLP,
)


class MTPLatentMoE(nn.Module):
    """Single-residual-stream Shortcut Latent MoE for the MTP draft layer."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.n_routed_experts
        self.top_k = args.num_experts_per_tok
        self.routed_scale = args.routed_scaling_factor
        self.bias_space = args.router_bias_space
        self.use_load_balancing_bias = args.use_load_balancing_bias

        self.shortcut_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.gate = nn.Linear(args.hidden_size, args.n_routed_experts, bias=False)
        if self.use_load_balancing_bias:
            self.router_biases = mx.zeros((args.n_routed_experts,), dtype=mx.float32)

        self.routed_expert_down_proj = nn.Linear(
            args.hidden_size, args.moe_latent_size, bias=False
        )
        self.experts = SwitchClampedReLU2MLP(
            input_dims=args.moe_latent_size,
            hidden_dims=args.moe_intermediate_size,
            num_experts=args.n_routed_experts,
            clamp_scale=args.activation_tanh_clamp_scale,
        )
        self.routed_expert_norm = nn.RMSNorm(
            args.moe_latent_size, eps=args.rms_norm_eps
        )
        self.routed_expert_up_proj = nn.Linear(
            args.moe_latent_size, args.hidden_size, bias=False
        )
        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=args.hidden_size,
            intermediate_size=args.moe_intermediate_size * args.n_shared_experts,
            clamp_scale=args.activation_tanh_clamp_scale,
        )

    def __call__(self, ffn_input: mx.array, pre_attn_residual: mx.array) -> mx.array:
        shortcut = self.shortcut_norm(pre_attn_residual)
        logits = self.gate(shortcut.astype(mx.float32))
        inds, weights = moe_route_compiled(
            logits,
            self.router_biases if self.use_load_balancing_bias else None,
            self.top_k,
            self.routed_scale,
            self.bias_space == "logit",
        )
        z = self.routed_expert_down_proj(shortcut)
        expert_outs = self.experts(z, inds)
        routed = mx.sum(expert_outs * weights.astype(shortcut.dtype)[..., None], axis=-2)
        routed = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        return routed + self.shared_experts(ffn_input)


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-stream Sparse MQA + Shortcut Latent MoE block for ML5 MTP."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.self_attn = MistralSparseMQAAttention(args, has_indexer=True)
        self.mlp = MTPLatentMoE(args)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[KVCache] = None,
        indexer_cache: Optional[Dict[str, mx.array]] = None,
    ) -> mx.array:
        residual = x
        normed_attn = self.input_layernorm(x)
        attn_out = self.self_attn(
            normed_attn, mask=None, cache=cache, indexer_cache=indexer_cache
        )
        residual = residual + attn_out
        normed_ffn = self.post_attention_layernorm(residual)
        ffn_out = self.mlp(normed_ffn, x)
        return residual + ffn_out


class MistralLarge5MTP(nn.Module):
    """Sequential MTP drafter sharing `embed_tokens` and `lm_head` with the target model."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.norm_e = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.norm_h = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.eagle_linear = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
        self.layer = MistralLarge5MTPDecoderLayer(args)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs_embeds: mx.array,
        hidden_states: mx.array,
        cache: Optional[KVCache] = None,
        indexer_cache: Optional[Dict[str, mx.array]] = None,
    ) -> mx.array:
        e = self.norm_e(inputs_embeds)
        h = self.norm_h(hidden_states)
        x = self.eagle_linear(mx.concatenate([e, h], axis=-1))
        x = self.layer(x, cache=cache, indexer_cache=indexer_cache)
        return self.norm(x)

    def make_cache(self) -> Tuple[KVCache, Dict[str, mx.array]]:
        return KVCache(), {}


def load_mtp_head(
    model_dir: str | Path, args: ModelArgs
) -> Optional[MistralLarge5MTP]:
    """Load optional `mtp.safetensors` + `mtp_config.json` from `model_dir` if present."""
    model_dir = Path(model_dir)
    mtp_weights_path = model_dir / "mtp.safetensors"
    mtp_cfg_path = model_dir / "mtp_config.json"
    if not mtp_weights_path.exists():
        return None

    mtp = MistralLarge5MTP(args)
    if mtp_cfg_path.exists():
        qcfg = json.loads(mtp_cfg_path.read_text())
        from .loader import _is_quantizable_non_expert

        if qcfg.get("preset") == "q3-mixed":
            nn.quantize(
                mtp,
                group_size=qcfg.get("expert_group_size", 64),
                bits=qcfg.get("expert_bits", 3),
                mode="affine",
                class_predicate=lambda p, m: ".experts." in p and hasattr(m, "to_quantized"),
            )
            ne_gs = qcfg.get("non_expert_group_size", 64)
            nn.quantize(
                mtp,
                group_size=ne_gs,
                bits=qcfg.get("non_expert_bits", 4),
                mode="affine",
                class_predicate=lambda p, m: _is_quantizable_non_expert(p, m, ne_gs),
            )
        elif qcfg.get("preset") == "mxfp4":
            nn.quantize(
                mtp,
                group_size=32,
                bits=4,
                mode="mxfp4",
                class_predicate=lambda p, m: ".experts." in p and hasattr(m, "to_quantized"),
            )
            ne_bits = qcfg.get("non_expert_bits")
            if ne_bits is not None:
                ne_mode = qcfg.get("non_expert_mode", "affine")
                ne_gs = qcfg.get("non_expert_group_size", 32 if ne_mode == "mxfp8" else 64)
                nn.quantize(
                    mtp,
                    group_size=ne_gs,
                    bits=ne_bits,
                    mode=ne_mode,
                    class_predicate=lambda p, m: _is_quantizable_non_expert(p, m, ne_gs),
                )

    weights = mx.load(str(mtp_weights_path))
    mtp.load_weights(list(weights.items()), strict=True)
    mx.eval(mtp.parameters())
    return mtp
