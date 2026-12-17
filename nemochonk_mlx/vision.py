"""Pixtral Vision Tower for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).

Implements the exact 30-layer Pixtral ViT + 2D RoPE + 2x2 PatchMerger + GeLU-approx
Vision-Language Adapter matching Mistral's reference checkpoint (276 tensors):
- patch_conv (stride=14) -> ln_pre (RMSNorm)
- 30 transformer layers (16 heads, head_dim=128, 2D RoPE theta=10000, SwiGLU FFN)
- pre_mm_projector_norm -> 2x2 PatchMerger (8192 -> 2048) -> VL Adapter (2048 -> 3072 -> 3072)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@dataclass
class VisionArgs:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 1540
    patch_size: int = 14
    spatial_merge_size: int = 2
    rope_theta: float = 10000.0
    text_hidden_size: int = 3072
    image_token_id: int = 10
    rms_norm_eps: float = 1e-5

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VisionArgs":
        return cls(
            hidden_size=d.get("hidden_size", 2048),
            intermediate_size=d.get("intermediate_size", 6144),
            num_hidden_layers=d.get("num_hidden_layers", 30),
            num_attention_heads=d.get("num_attention_heads", 16),
            num_channels=d.get("num_channels", 3),
            image_size=d.get("image_size", 1540),
            patch_size=d.get("patch_size", 14),
            spatial_merge_size=d.get("spatial_merge_size", 2),
            rope_theta=d.get("rope_theta", 10000.0),
            text_hidden_size=d.get("text_hidden_size", 3072),
            image_token_id=d.get("image_token_id", 10),
            rms_norm_eps=d.get("rms_norm_eps", 1e-5),
        )


def compute_2d_rope_cos_sin(
    height: int, width: int, head_dim: int, theta: float = 10000.0
) -> Tuple[mx.array, mx.array]:
    """Compute Pixtral 2D rotary cos/sin tables of shape `[1, height * width, 1, head_dim // 2]`."""
    freqs = 1.0 / (theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))
    h = mx.arange(height, dtype=mx.float32)
    w = mx.arange(width, dtype=mx.float32)
    freqs_h = h[:, None] * freqs[::2][None, :]   # [H, head_dim // 4]
    freqs_w = w[:, None] * freqs[1::2][None, :]  # [W, head_dim // 4]

    fh = mx.broadcast_to(freqs_h[:, None, :], (height, width, freqs_h.shape[-1]))
    fw = mx.broadcast_to(freqs_w[None, :, :], (height, width, freqs_w.shape[-1]))
    angles = mx.concatenate([fh, fw], axis=-1).reshape(1, height * width, 1, head_dim // 2)
    return mx.cos(angles), mx.sin(angles)


def apply_2d_rope(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> Tuple[mx.array, mx.array]:
    """Apply interleaved complex 2D RoPE to `q, k` of shape `[B, N, H, D]`."""
    def _rot(x: mx.array) -> mx.array:
        x_f = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
        x_re = x_f[..., 0]
        x_im = x_f[..., 1]
        out_re = x_re * cos - x_im * sin
        out_im = x_re * sin + x_im * cos
        return mx.stack([out_re, out_im], axis=-1).reshape(x.shape).astype(x.dtype)

    return _rot(q), _rot(k)


class PixtralAttention(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.head_dim = args.hidden_size // args.num_attention_heads
        self.scale = self.head_dim**-0.5

        self.wq = nn.Linear(args.hidden_size, args.hidden_size, bias=False)
        self.wk = nn.Linear(args.hidden_size, args.hidden_size, bias=False)
        self.wv = nn.Linear(args.hidden_size, args.hidden_size, bias=False)
        self.wo = nn.Linear(args.hidden_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        B, N, _ = x.shape
        q = self.wq(x).reshape(B, N, self.num_heads, self.head_dim)
        k = self.wk(x).reshape(B, N, self.num_heads, self.head_dim)
        v = self.wv(x).reshape(B, N, self.num_heads, self.head_dim)

        q, k = apply_2d_rope(q, k, cos, sin)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(B, N, self.num_heads * self.head_dim)
        return self.wo(out)


class PixtralFeedForward(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.w1 = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.w2 = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
        self.w3 = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class PixtralTransformerBlock(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.attention_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attention = PixtralAttention(args)
        self.ffn_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.feed_forward = PixtralFeedForward(args)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.attention(self.attention_norm(x), cos, sin)
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class PixtralTransformer(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.layers = [PixtralTransformerBlock(args) for _ in range(args.num_hidden_layers)]

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x, cos, sin)
        return x


class PixtralVisionEncoder(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.args = args
        self.patch_conv = nn.Conv2d(
            in_channels=args.num_channels,
            out_channels=args.hidden_size,
            kernel_size=args.patch_size,
            stride=args.patch_size,
            bias=False,
        )
        self.ln_pre = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.transformer = PixtralTransformer(args)

    def __call__(self, image_nhwc: mx.array) -> Tuple[mx.array, int, int]:
        """Encode a single `[1, H, W, 3]` image into `[1, H_p * W_p, D]` patch features."""
        patches = self.patch_conv(image_nhwc)  # [1, H_p, W_p, D]
        _, hp, wp, d = patches.shape
        x = self.ln_pre(patches.reshape(1, hp * wp, d))
        head_dim = self.args.hidden_size // self.args.num_attention_heads
        cos, sin = compute_2d_rope_cos_sin(hp, wp, head_dim, self.args.rope_theta)
        x = self.transformer(x, cos, sin)
        return x, hp, wp


class PatchMerger(nn.Module):
    """Exact channel-major 2x2 spatial patch merger matching Pixtral `F.unfold`."""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.spatial_merge_size = args.spatial_merge_size
        self.merging_layer = nn.Linear(
            args.hidden_size * (args.spatial_merge_size**2),
            args.hidden_size,
            bias=False,
        )

    def __call__(self, x: mx.array, hp: int, wp: int) -> mx.array:
        s = self.spatial_merge_size
        d = x.shape[-1]
        # [H_p, W_p, D] -> [H_p//s, s, W_p//s, s, D] -> [H_p//s, W_p//s, D, s, s]
        grid = x.reshape(hp // s, s, wp // s, s, d).transpose(0, 2, 4, 1, 3)
        merged = grid.reshape((hp // s) * (wp // s), d * s * s)
        return self.merging_layer(merged)


class VisionLanguageAdapter(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.w_in = nn.Linear(args.hidden_size, args.text_hidden_size, bias=False)
        self.w_out = nn.Linear(args.text_hidden_size, args.text_hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w_out(nn.gelu_approx(self.w_in(x)))


class MistralLarge5VisionTower(nn.Module):
    """Full Pixtral Vision Tower + PatchMerger + VL Adapter for NemoChonk."""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.args = args
        self.vision_encoder = PixtralVisionEncoder(args)
        self.pre_mm_projector_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.patch_merger = PatchMerger(args)
        self.vision_language_adapter = VisionLanguageAdapter(args)

    def encode_images(self, images_chw: List[np.ndarray]) -> mx.array:
        """Encode a list of mistral-common CHW float32 images into `[N_total, text_D]`."""
        feats = []
        for img_chw in images_chw:
            # Convert CHW -> [1, H, W, C] bfloat16
            img_nhwc = mx.array(
                np.transpose(img_chw, (1, 2, 0))[None, ...], dtype=mx.bfloat16
            )
            x, hp, wp = self.vision_encoder(img_nhwc)
            x = self.pre_mm_projector_norm(x[0])
            x = self.patch_merger(x, hp, wp)
            x = self.vision_language_adapter(x)
            feats.append(x)
        return mx.concatenate(feats, axis=0) if len(feats) > 1 else feats[0]


def splice_vision_embeddings(
    token_ids: List[int],
    text_embeds: mx.array,
    vision_embeds: mx.array,
    image_token_id: int = 10,
) -> mx.array:
    """Replace `image_token_id` placeholder rows in `text_embeds` (`[1, T, D]`) with `vision_embeds`."""
    positions = [i for i, tid in enumerate(token_ids) if tid == image_token_id]
    if not positions:
        return text_embeds
    if len(positions) != vision_embeds.shape[0]:
        raise ValueError(
            f"Image token count mismatch: {len(positions)} placeholders vs "
            f"{vision_embeds.shape[0]} vision features"
        )
    idx = mx.array(positions, dtype=mx.int32)
    out = mx.array(text_embeds)
    out[0, idx, :] = vision_embeds.astype(text_embeds.dtype)
    return out


def load_vision_tower(model_dir: str | Path) -> Optional[MistralLarge5VisionTower]:
    """Load optional `vision.safetensors` + `vision_config.json` from `model_dir` if present."""
    model_dir = Path(model_dir)
    w_path = model_dir / "vision.safetensors"
    cfg_path = model_dir / "vision_config.json"
    if not w_path.exists() or not cfg_path.exists():
        return None

    cfg = json.loads(cfg_path.read_text())
    args = VisionArgs.from_dict(cfg)
    tower = MistralLarge5VisionTower(args)

    q_bits = cfg.get("quant_bits")
    if q_bits is not None:
        q_gs = cfg.get("quant_group_size", 64)
        q_mode = cfg.get("quant_mode", "affine")
        nn.quantize(
            tower,
            group_size=q_gs,
            bits=q_bits,
            mode=q_mode,
            class_predicate=lambda p, m: isinstance(m, nn.Linear)
            and (m.weight.shape[-1] % q_gs == 0),
        )

    weights = mx.load(str(w_path))
    tower.load_weights(list(weights.items()), strict=True)
    mx.eval(tower.parameters())
    return tower
