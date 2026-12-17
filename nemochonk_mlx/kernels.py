"""Custom Metal kernels (mx.fast.metal_kernel) & compiled ops for NemoChonk MLX.

Apple Silicon Metal optimizations:
1. `clamped_relu2_metal`: fuses FP32 cast + div + tanh + mul + relu + square in 1 Metal kernel.
2. `gated_group_rms_norm_metal`: fuses x * silu(gate) + group RMSNorm (head_v_dim=64) + weight
   in 1 Metal kernel using `simd_sum` reduction (zero intermediate VRAM round-trip).
3. Compiled wide-residual read/write ops via `@mx.compile(shapeless=True)`.
"""

from functools import partial

import mlx.core as mx
import mlx.nn as nn

# ---------------------------------------------------------------------------
# 1. Fused Clamped Squared-ReLU Metal Kernel
#    relu(scale * tanh(x.float() / scale))^2
# ---------------------------------------------------------------------------
_CLAMPED_RELU2_SRC = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n_elems[0]) return;
    float x = float(inp[elem]);
    float s = float(scale[0]);
    float c = s * metal::precise::tanh(x / s);
    // Match BF16 rounding point before relu+square
    T ct = T(c);
    float r = metal::max(0.0f, float(ct));
    out[elem] = T(r * r);
"""

_clamped_relu2_kernel = mx.fast.metal_kernel(
    name="nemochonk_clamped_relu2",
    input_names=["inp", "scale", "n_elems"],
    output_names=["out"],
    source=_CLAMPED_RELU2_SRC,
)


def clamped_relu2_metal(x: mx.array, clamp_scale: float = 16.0) -> mx.array:
    """Fused Metal kernel for `relu(scale * tanh(x.float() / scale))^2`.

    Uses a single compiled kernel per dtype (N passed as buffer, never as template)
    so varying prompt lengths never trigger Metal shader recompilation.
    """
    n = x.size
    if n == 0:
        return x
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(
            x.dtype
        )
        r = nn.relu(clamped)
        return r * r

    scale_arr = mx.array([clamp_scale], dtype=mx.float32)
    n_arr = mx.array([n], dtype=mx.uint32)
    tg = min(256, n)
    grid_x = ((n + tg - 1) // tg) * tg
    (out,) = _clamped_relu2_kernel(
        inputs=[x, scale_arr, n_arr],
        template=[("T", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 2. Fused Gated Group RMSNorm Metal Kernel (norm_before_gate=False, SiLU)
#    Computes RMSNorm_per_head(x * silu(gate)) * weight in a single pass.
#    Each threadgroup handles one (token, head) vector of length D (e.g. 64).
# ---------------------------------------------------------------------------
_GATED_GROUP_RMSNORM_SRC = """
    uint group_idx = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint head_idx = group_idx % NUM_HEADS;
    uint base = group_idx * HEAD_DIM;

    float g = float(gate[base + tid]);
    float silu_g = g / (1.0f + metal::exp(-g));
    float val = float(inp[base + tid]) * silu_g;

    // Parallel reduction across threadgroup (supports HEAD_DIM up to 1024)
    threadgroup float shared[32];
    float sq = val * val;
    float simd_s = simd_sum(sq);
    uint simd_lane = tid & 31u;
    uint simd_id = tid >> 5u;
    if (simd_lane == 0u) {
        shared[simd_id] = simd_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simds = (HEAD_DIM + 31u) >> 5u;
    float total_sq = 0.0f;
    for (uint i = 0; i < num_simds; ++i) {
        total_sq += shared[i];
    }
    float inv_rms = metal::rsqrt(total_sq / float(HEAD_DIM) + float(eps[0]));
    float w = float(weight[head_idx * HEAD_DIM + tid]);
    out[base + tid] = T(val * inv_rms * w);
"""

_gated_group_rmsnorm_kernel = mx.fast.metal_kernel(
    name="nemochonk_gated_group_rmsnorm",
    input_names=["inp", "gate", "weight", "eps"],
    output_names=["out"],
    source=_GATED_GROUP_RMSNORM_SRC,
)


def gated_group_rms_norm_metal(
    x: mx.array,
    gate: mx.array,
    weight: mx.array,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-5,
) -> mx.array:
    """Fused Metal kernel for `RMSNormGated(group_size=head_dim, norm_before_gate=False, silu)`."""
    if (
        mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or head_dim > 1024
        or (head_dim % 32) != 0
    ):
        B, T, _ = x.shape
        gated = (x * nn.silu(gate)).reshape(B, T, num_heads, head_dim)
        w = weight.reshape(num_heads, head_dim)
        return (mx.fast.rms_norm(gated, None, eps) * w).reshape(B, T, num_heads * head_dim)

    num_groups = x.size // head_dim
    eps_arr = mx.array([eps], dtype=mx.float32)
    (out,) = _gated_group_rmsnorm_kernel(
        inputs=[x, gate, weight, eps_arr],
        template=[("T", x.dtype), ("HEAD_DIM", head_dim), ("NUM_HEADS", num_heads)],
        grid=(num_groups * head_dim, 1, 1),
        threadgroup=(head_dim, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 3. Compiled Wide Residual ops & MoE Router (zero-overhead fusion via mx.compile)
# ---------------------------------------------------------------------------
@partial(mx.compile, shapeless=True)
def wide_residual_read_compiled(streams: mx.array, read_logit: mx.array) -> mx.array:
    factors = mx.sigmoid(read_logit.astype(mx.float32)).astype(streams.dtype)
    return mx.sum(streams * factors[:, None], axis=-2)


@partial(mx.compile, shapeless=True)
def wide_residual_write_compiled(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
) -> mx.array:
    w = (2.0 * mx.sigmoid(write_logit.astype(mx.float32))).astype(streams.dtype)
    r = (1.0 - max_forget * mx.sigmoid(-retention_logit.astype(mx.float32))).astype(
        streams.dtype
    )
    return streams * r[:, None] + update[..., None, :] * w[:, None]


@partial(mx.compile, shapeless=True)
def causal_conv1d_step_silu(conv_input: mx.array, conv_weight_2d: mx.array) -> mx.array:
    """Fast T=1 decode depthwise causal Conv1d + SiLU (avoids generic Conv1d overhead).
    conv_input: [B, K, C], conv_weight_2d: [K, C] -> [B, 1, C]
    """
    return nn.silu(mx.sum(conv_input * conv_weight_2d[None, :, :], axis=1, keepdims=True))
