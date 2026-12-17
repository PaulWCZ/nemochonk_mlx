"""Exact numerical parity tests for custom Metal kernels."""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import gated_delta_kernel

from nemochonk_mlx.kernels import (
    causal_conv1d_step_silu,
    clamped_relu2_metal,
    gated_group_rms_norm_metal,
    gdp_householder_metal,
    wide_residual_read_compiled,
    wide_residual_read_rmsnorm_metal,
)


def test_clamped_relu2_metal_parity():
    mx.random.seed(0)
    for dtype in (mx.float32, mx.bfloat16):
        x = (mx.random.normal((4, 10, 4096)) * 5.0).astype(dtype)
        ref = nn.relu((16.0 * mx.tanh(x.astype(mx.float32) / 16.0)).astype(dtype))
        ref = ref * ref
        got = clamped_relu2_metal(x, clamp_scale=16.0)
        mx.eval(ref, got)
        max_diff = mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()
        tol = 1e-4 if dtype == mx.float32 else 2.0  # bf16 rounding at ~256
        assert max_diff < tol, f"dtype={dtype}: max_diff={max_diff}"


def test_gated_group_rms_norm_metal_parity():
    mx.random.seed(1)
    B, T, H, D = 2, 5, 24, 64
    for dtype in (mx.float32, mx.bfloat16):
        x = mx.random.normal((B, T, H * D)).astype(dtype)
        gate = mx.random.normal((B, T, H * D)).astype(dtype)
        w = (mx.random.normal((H * D,)) * 0.5 + 1.0).astype(dtype)

        ref = (
            mx.fast.rms_norm((x * nn.silu(gate)).reshape(B, T, H, D), None, 1e-5)
            * w.reshape(H, D)
        ).reshape(B, T, H * D)
        got = gated_group_rms_norm_metal(x, gate, w, num_heads=H, head_dim=D, eps=1e-5)
        mx.eval(ref, got)
        max_diff = mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()
        tol = 1e-4 if dtype == mx.float32 else 0.1  # 1 ULP in bf16 around ~8.0 is 0.0625
        assert max_diff < tol, f"dtype={dtype}: max_diff={max_diff}"


def test_causal_conv1d_step_silu_parity():
    mx.random.seed(2)
    B, K, C = 1, 4, 128
    conv = nn.Conv1d(C, C, kernel_size=K, groups=C, bias=False)
    x = mx.random.normal((B, K, C))
    ref = nn.silu(conv(x))
    w_2d = conv.weight.squeeze(-1).T  # [K, C]
    got = causal_conv1d_step_silu(x, w_2d)
    mx.eval(ref, got)
    max_diff = mx.max(mx.abs(ref - got)).item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"


def test_wide_residual_read_rmsnorm_metal_parity():
    mx.random.seed(3)
    B, T, S, D = 2, 5, 3, 3072
    for dtype in (mx.float32, mx.bfloat16):
        streams = mx.random.normal((B, T, S, D)).astype(dtype)
        read_logit = mx.array([0.2, -0.5, 0.8], dtype=mx.float32)
        w = (mx.random.normal((D,)) * 0.2 + 1.0).astype(dtype)

        ref = mx.fast.rms_norm(wide_residual_read_compiled(streams, read_logit), w, 1e-5)
        got = wide_residual_read_rmsnorm_metal(streams, read_logit, w, 1e-5)
        mx.eval(ref, got)
        max_diff = mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()
        tol = 1e-4 if dtype == mx.float32 else 0.05
        assert max_diff < tol, f"dtype={dtype}: max_diff={max_diff}"


def test_gdp_householder_metal_parity():
    mx.random.seed(4)
    B, T, Hk, Hv, Dk, Dv, H = 1, 5, 4, 8, 64, 32, 3
    for dtype in (mx.float32, mx.bfloat16):
        q = (mx.random.normal((B, T, Hk, Dk)) * 0.1).astype(dtype)
        k = (mx.random.normal((B, T, Hk, H, Dk)) * 0.1).astype(dtype)
        v = (mx.random.normal((B, T, Hv, H, Dv)) * 0.1).astype(dtype)
        g = mx.sigmoid(mx.random.normal((B, T, Hv))).astype(mx.float32)
        beta = mx.sigmoid(mx.random.normal((B, T, Hv, H))).astype(mx.float32)
        state = (mx.random.normal((B, Hv, Dv, Dk)) * 0.1).astype(mx.float32)

        zeros_q = mx.zeros((B, T, H - 1, Hk, Dk), dtype=dtype)
        q_exp = mx.concatenate([zeros_q, q[:, :, None, :, :]], axis=2).reshape(B, T * H, Hk, Dk)
        k_exp = k.transpose(0, 1, 3, 2, 4).reshape(B, T * H, Hk, Dk)
        v_exp = v.transpose(0, 1, 3, 2, 4).reshape(B, T * H, Hv, Dv)
        ones_g = mx.ones((B, T, H - 1, Hv), dtype=mx.float32)
        g_exp = mx.concatenate([g[:, :, None, :], ones_g], axis=2).reshape(B, T * H, Hv)
        beta_exp = beta.transpose(0, 1, 3, 2).reshape(B, T * H, Hv)

        y_ref, s_ref = gated_delta_kernel(q_exp, k_exp, v_exp, g_exp, beta_exp, state)
        y_ref = y_ref[:, H - 1 :: H]

        y_got, s_got, snaps = gdp_householder_metal(
            q, k, v, g, beta, state, return_snapshots=True
        )
        mx.eval(y_ref, s_ref, y_got, s_got, snaps)
        dy = mx.max(mx.abs(y_ref.astype(mx.float32) - y_got.astype(mx.float32))).item()
        ds = mx.max(mx.abs(s_ref - s_got)).item()
        ds_last = mx.max(mx.abs(s_got - snaps[:, -1])).item()
        tol = 1e-4 if dtype == mx.float32 else 1e-2
        assert dy < tol, f"dtype={dtype}: dy={dy}"
        assert ds < 1e-4, f"dtype={dtype}: ds={ds}"
        assert ds_last == 0.0
