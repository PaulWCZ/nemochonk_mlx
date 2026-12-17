# nemochonk-mlx

Day-0 Apple Silicon (**MLX**) port of **Mistral 5 Nano Preview** ([`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)) — **95.2B total parameters / 6.7B active parameters** — running at **52 tokens/sec** locally on a **64 GB MacBook Pro (M4 Pro)**.

![NemoChonk 95B in MLX on Apple M4 Pro](assets/plates/plate_01_hero.png)

## Highlights
- **52.0 tok/s** sustained decode (400 tokens) on an **Apple M4 Pro 64 GB**, **42.6 GB peak Metal RAM**, **8.7 s** load time.
- **Full architecture from scratch in MLX**:
  - **40 hybrid blocks** (`72` sublayers): **32 GDP** (*Gated DeltaProduct*, `H=3` Householder steps on MLX's native Metal `gated_delta_kernel`) + **8 DSA** (*NoPE Sparse MQA* with top-2048 Lightning Indexer).
  - **3-stream Wide Residuals** (learned read, write, and retention gates).
  - **28 Shortcut Latent MoE blocks** (512 routed experts in 768-dim latent space, top-10 + 1 shared expert, tanh-clamped squared-ReLU).
- **Custom Metal kernels & GEMM fusions** (`nemochonk_mlx/kernels.py`):
  - `clamped_relu2` custom Metal kernel (**1.62×** faster than baseline).
  - `gated_group_rms_norm` custom Metal kernel with `simd_sum` (**1.06×** faster, FP32 internal accumulation).
  - Fused GEMMs at conversion time (`wqkv_gate`, `w_decay_beta`, `qkv_proj`, `indexer.wk_weights_proj`).
- **Low-memory streaming converter** (`< 3 GB` peak RAM, `2m 47s` for 95.2B params):
  - `--mode q3-mixed` (~43.3 GB) for **64 GB Macs** (3-bit routed experts + 4-bit linears).
  - `--mode mxfp4` (~59 GB) for **96/128 GB+ Macs** (zero re-quantization — Mistral's native MXFP4 weights are 100% bit-compatible with MLX's `mxfp4`).
- **Live Editorial Dashboard** (`dashboard/server.py`) with real-time SSE token streaming, throughput chart, and Metal memory telemetry.

## Quick Start

### 1. Install
```bash
git clone https://github.com/PaulWCZ/nemochonk_mlx.git
cd nemochonk_mlx
uv venv .venv
uv pip install --python .venv/bin/python -e .
```

### 2. Download pre-converted 64 GB Mac weights (or convert yourself)

**Option A — Pre-converted Q3-Mixed weights (43.3 GB, ready for 64 GB Macs):**
```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('PAULWTCZ/NemoChonk-Nano-95B-A7B-Preview-MLX-Q3-Mixed', local_dir='models/nemochonk_q3_mixed')"
```

**Option B — Convert directly from Mistral's official checkpoint:**
```bash
# 1. Download official checkpoint (63.3 GB)
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('mistralai/NemoChonk-Nano-95B-A7B-Preview', local_dir='models/hf_raw')"

# 2. Convert in streaming mode (< 3 GB RAM)
# For 64 GB Macs (Q3-Mixed, ~43.3 GB):
.venv/bin/python scripts/convert_nemochonk.py --src models/hf_raw --dst models/nemochonk_q3_mixed --mode q3-mixed

# For 96/128 GB+ Macs (native MXFP4, ~59 GB):
.venv/bin/python scripts/convert_nemochonk.py --src models/hf_raw --dst models/nemochonk_mxfp4 --mode mxfp4
```

### 3. Run Inference (CLI or Live Dashboard)
```bash
# CLI generation
.venv/bin/python scripts/generate.py \
  --model models/nemochonk_q3_mixed \
  --prompt "How many prime numbers are there below 100? Answer concisely." \
  --reasoning-effort low

# Live web dashboard (http://127.0.0.1:8055)
.venv/bin/python dashboard/server.py --model models/nemochonk_q3_mixed
```

## Benchmarks (Apple M4 Pro · 64 GB Unified Memory)

| Benchmark (`q3-mixed`) | Load Time | Peak Metal RAM | Sustained Decode | Notes |
| --- | ---: | ---: | ---: | --- |
| Primes < 100 (`low`, 115 tok) | 9.1 s | 42.59 GB | **49.9 tok/s** | Exact answer with CoT verification |
| Manacher Algorithm (`low`, 400 tok) | 8.7 s | 42.66 GB | **52.0 tok/s** | Coherent algorithmic reasoning |

### Measured Metal Kernel Micro-Benchmarks (95B shapes)

| Operation | Baseline | Optimized | Speedup | Status |
| --- | ---: | ---: | ---: | --- |
| `clamped_relu2` `[1, 10, 4096]` bf16 | 0.251 ms | **0.155 ms** | **1.62×** | Kept |
| `gated_group_rms_norm` `[1, 1, 1536]` | 0.186 ms | **0.176 ms** | **1.06×** | Kept |
| `GDP wqkv_gate` Q4 `[3072 → 18432]` | 0.462 ms (4 GEMMs) | **0.430 ms** (1 GEMM) | **1.07×** | Kept |
| `GDP Conv1d+SiLU` T=1 `[1, 4, 16896]` | **0.166 ms** (`nn.Conv1d`) | 0.181 ms (compiled dot) | 0.92× | Dropped |

## Tests
```bash
.venv/bin/pytest -v
```
All **11/11 tests pass** on Metal GPU (config parsing, custom Metal kernel parity, prefill vs incremental decode parity for dense & sparse DSA, MXFP4/Q3 quantization, 60,861 HF tensor key mapping, and end-to-end streaming converter).

## Documentation
- [JOURNAL.md](JOURNAL.md) — Chronological engineering log (discoveries, bugs caught, benchmarks).
- [docs/architecture.md](docs/architecture.md) — Full architectural breakdown of Mistral 5 Nano Preview.

## License
- Code in this repository: MIT License.
- Model weights remain subject to the **Mistral 5 Ecosystem Open-Weight License** (`LICENSE.md`).
