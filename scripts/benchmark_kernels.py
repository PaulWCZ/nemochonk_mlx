"""Micro-benchmark on Apple Silicon Metal GPU at exact NemoChonk-95B shapes:
compares baseline MLX ops vs custom Metal kernels & GEMM fusions.
"""

import time

import mlx.core as mx
import mlx.nn as nn

from nemochonk_mlx.kernels import (
    causal_conv1d_step_silu,
    clamped_relu2_metal,
    gated_group_rms_norm_metal,
)


def bench(fn, iters: int = 200, warmup: int = 30) -> float:
    for _ in range(warmup):
        y = fn()
        mx.eval(y)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        y = fn()
        mx.eval(y)
    mx.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


def main():
    print(f"Device: {mx.default_device()} | {mx.metal.device_info().get('device_name', '')}\n")

    # 1. ClampedReLU2 on MoE decode tensor [1, 10, 4096] (bf16)
    x_moe = mx.random.normal((1, 10, 4096)).astype(mx.bfloat16)
    mx.eval(x_moe)

    def naive_clamped():
        c = (16.0 * mx.tanh(x_moe.astype(mx.float32) / 16.0)).astype(mx.bfloat16)
        r = nn.relu(c)
        return r * r

    t_naive = bench(naive_clamped)
    t_metal = bench(lambda: clamped_relu2_metal(x_moe, 16.0))
    print(
        f"1) clamped_relu2 [1, 10, 4096] bf16 : "
        f"naïf={t_naive:.3f} ms | Metal kernel={t_metal:.3f} ms | speedup={t_naive/t_metal:.2f}x"
    )

    # 2. Gated Group RMSNorm on GDP decode [1, 1, 1536] (24 heads x 64) bf16
    x_gdp = mx.random.normal((1, 1, 1536)).astype(mx.bfloat16)
    g_gdp = mx.random.normal((1, 1, 1536)).astype(mx.bfloat16)
    w_gdp = mx.ones((1536,), dtype=mx.bfloat16)
    mx.eval(x_gdp, g_gdp, w_gdp)

    def naive_gnorm():
        gated = (x_gdp * nn.silu(g_gdp)).reshape(1, 1, 24, 64)
        return (mx.fast.rms_norm(gated, None, 1e-5) * w_gdp.reshape(24, 64)).reshape(1, 1, 1536)

    t_naive = bench(naive_gnorm)
    t_metal = bench(lambda: gated_group_rms_norm_metal(x_gdp, g_gdp, w_gdp, 24, 64, 1e-5))
    print(
        f"2) gated_group_rms_norm [1, 1, 1536] : "
        f"naïf={t_naive:.3f} ms | Metal kernel={t_metal:.3f} ms | speedup={t_naive/t_metal:.2f}x"
    )

    # 3. GDP Conv1d T=1 step [1, 4, 16896] bf16
    conv_dim = 3072 + 9216 + 4608
    conv = nn.Conv1d(conv_dim, conv_dim, kernel_size=4, groups=conv_dim, bias=False)
    conv.weight = conv.weight.astype(mx.bfloat16)
    x_conv = mx.random.normal((1, 4, conv_dim)).astype(mx.bfloat16)
    w_2d = conv.weight.squeeze(-1).T
    mx.eval(x_conv, w_2d, conv.weight)

    t_naive = bench(lambda: nn.silu(conv(x_conv)))
    t_fast = bench(lambda: causal_conv1d_step_silu(x_conv, w_2d))
    print(
        f"3) GDP Conv1d+SiLU T=1 [1, 4, {conv_dim}] : "
        f"nn.Conv1d={t_naive:.3f} ms | compiled dot={t_fast:.3f} ms | speedup={t_naive/t_fast:.2f}x"
    )

    # 4. GDP Q/K/V/Gate fused GEMM vs 4 separate GEMMs (Q4 affine, dim=3072 -> 18432)
    x_h = mx.random.normal((1, 1, 3072)).astype(mx.bfloat16)
    wq = nn.Linear(3072, 3072, bias=False).to_quantized(group_size=64, bits=4)
    wk = nn.Linear(3072, 9216, bias=False).to_quantized(group_size=64, bits=4)
    wv = nn.Linear(3072, 4608, bias=False).to_quantized(group_size=64, bits=4)
    wg = nn.Linear(3072, 1536, bias=False).to_quantized(group_size=64, bits=4)
    wfused = nn.Linear(3072, 18432, bias=False).to_quantized(group_size=64, bits=4)
    mx.eval(x_h, wq.parameters(), wk.parameters(), wv.parameters(), wg.parameters(), wfused.parameters())

    t_sep = bench(lambda: mx.concatenate([wq(x_h), wk(x_h), wv(x_h), wg(x_h)], axis=-1))
    t_fus = bench(lambda: wfused(x_h))
    print(
        f"4) GDP wqkv_gate Q4 [3072 -> 18432]  : "
        f"4 GEMMs={t_sep:.3f} ms | 1 fused GEMM={t_fus:.3f} ms | speedup={t_sep/t_fus:.2f}x"
    )


if __name__ == "__main__":
    main()
