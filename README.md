# nemochonk-mlx

Day-0 Apple Silicon (**MLX**) port of **Mistral 5 Nano Preview** ([`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)) — **95.2B total parameters / 6.7B active parameters** — running locally at **~50–52 tokens/sec** decode and **146–181 tokens/sec** warm prefill on a **64 GB MacBook Pro (M4 Pro)**.

Includes a **production-ready local API server** compatible with both **OpenAI** (Cursor, Cline, Roo Code, OpenAI SDK) and **Anthropic Messages** (**Claude Code**).

## Highlights
- **~50–52 tok/s** sustained decode & **146–181 tok/s** warm prefill on **Apple M4 Pro 64 GB**, **42.6 GB peak Metal RAM**, **8.2 s** load time.
- **Clean SoC / DRY architecture**:
  - `nemochonk_mlx/model.py` — pure MLX implementation of all 40 hybrid blocks (32 GDP `H=3` + 8 NoPE DSA + 28 Shortcut Latent MoE + 3-stream Wide Residuals).
  - `nemochonk_mlx/kernels.py` — fused custom Metal kernels (`clamped_relu2` **1.62×**, `wide_residual_read_rmsnorm` **1.14×**, `gated_group_rms_norm` **1.06×**) with cached scalar buffers & zero shape-dependent shader recompilation.
  - `nemochonk_mlx/engine.py` — single-thread Metal worker engine (`NemoChonkEngine`) with `mx.async_eval` GPU/CPU pipelining, Tekken v15 `[THINK]` / `[TOOL_CALLS]` parsing, and instant cancellation.
  - `nemochonk_mlx/server.py` — secure local server exposing `/v1/chat/completions` (OpenAI) and `/v1/messages` (Anthropic / Claude Code).
- **Low-memory streaming converter** (`< 3 GB` peak RAM, `2m 47s` for 95.2B params):
  - `--mode q3-mixed` (~43.3 GB) — **64 GB Macs** (3-bit routed experts + 4-bit fused trunk).
  - `--mode mxfp4-mxfp8` (~55 GB) — **96/128 GB Macs** (native MXFP4 experts + MXFP8 trunk).
  - `--mode mxfp4` (~59 GB) — **96/128 GB+ Macs** (native MXFP4 experts + BF16 trunk, zero expert re-quantization).

## Quick Start

### 1. Install
```bash
git clone https://github.com/PaulWCZ/nemochonk_mlx.git
cd nemochonk_mlx
uv venv .venv
uv pip install --python .venv/bin/python -e .
```

### 2. Download Weights (64 GB Mac Ready) or Convert Yourself

**Option A — Pre-converted Q3-Mixed weights (43.3 GB):**
```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('PaulWCZ/NemoChonk-Nano-95B-A7B-Preview-MLX-Q3-Mixed', local_dir='models/nemochonk_q3_mixed')"
```

**Option B — Convert directly from Mistral's official checkpoint:**
```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('mistralai/NemoChonk-Nano-95B-A7B-Preview', local_dir='models/hf_raw')"

# 64 GB Macs (Q3-Mixed, ~43.3 GB):
.venv/bin/python scripts/convert_nemochonk.py --src models/hf_raw --dst models/nemochonk_q3_mixed --mode q3-mixed

# 96/128 GB Macs (native MXFP4 experts + MXFP8 trunk, ~55 GB):
.venv/bin/python scripts/convert_nemochonk.py --src models/hf_raw --dst models/nemochonk_mxfp4_mxfp8 --mode mxfp4-mxfp8
```

### 3. Serve Locally (OpenAI + Claude Code / Anthropic API)
```bash
.venv/bin/nemochonk-serve --model models/nemochonk_q3_mixed --port 8080 --api-key local
```

**Use with Claude Code:**
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local claude --model nemochonk-95b
```

**Use with OpenAI SDK / Cursor / Cline / Roo Code:**
- Base URL: `http://127.0.0.1:8080/v1`
- API Key: `local`
- Model: `nemochonk-95b`

### 4. CLI Inference
```bash
.venv/bin/python scripts/generate.py \
  --model models/nemochonk_q3_mixed \
  --prompt "How many prime numbers are there below 100? Answer concisely." \
  --reasoning-effort low
```

## Security Defaults (`nemochonk-serve`)
- Binds strictly to `127.0.0.1` by default.
- Optional constant-time API key verification (`--api-key` via `Authorization: Bearer` or `x-api-key`).
- 10 MB request body cap (`413`), strict parameter validation (`400`), `X-Content-Type-Options: nosniff`, and zero stack traces leaked in HTTP responses.

## Benchmarks (Apple M4 Pro · 64 GB Unified Memory)

| Metric (`q3-mixed`) | Measured Result |
| --- | ---: |
| Load + Metal Warmup | **8.2 – 9.0 s** |
| Peak Metal RAM | **42.58 – 42.66 GB** (of 64 GB) |
| Warm Prefill | **146.0 – 181.7 tok/s** |
| Sustained Decode | **50.0 – 52.0 tok/s** |

### Measured Metal Micro-Benchmarks (95B shapes)

| Operation | Baseline | Optimized | Speedup | Status |
| --- | ---: | ---: | ---: | --- |
| `clamped_relu2` `[1, 10, 4096]` bf16 | 0.251 ms | **0.155 ms** | **1.62×** | Kept |
| `wide_residual_read_rmsnorm` `[1, 1, 3, 3072]` | 0.154 ms | **0.136 ms** | **1.14×** | Kept |
| `GDP wqkv_gate` Q4 `[3072 → 18432]` | 0.462 ms (4 GEMMs) | **0.430 ms** (1 GEMM) | **1.07×** | Kept |
| `gated_group_rms_norm` `[1, 1, 1536]` | 0.186 ms | **0.176 ms** | **1.06×** | Kept |
| `GDP Conv1d+SiLU` T=1 `[1, 4, 16896]` | **0.166 ms** (`nn.Conv1d`) | 0.181 ms (compiled dot) | 0.92× | Dropped |

## Tests
```bash
.venv/bin/pytest -v
```
All **16/16 tests pass** on Metal GPU (model parity, custom Metal kernels, 60,861 HF key mapping, all 4 converter presets including `mxfp4-mxfp8`, OpenAI & Anthropic/Claude Code SSE endpoints, auth & input validation).

## Documentation
- [JOURNAL.md](JOURNAL.md) — Chronological engineering log.
- [docs/architecture.md](docs/architecture.md) — Full Mistral 5 Nano architecture breakdown.

## License
- Code: MIT License (`LICENSE`).
- Weights: **Mistral 5 Ecosystem Open-Weight License**.
