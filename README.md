# nemochonk-mlx

Day-0 Apple Silicon (**MLX**) port of **Mistral 5 Nano Preview** ([`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)) — **95.2B total parameters / 6.7B active parameters** — running locally with **text + Pixtral Vision**, **native MTP speculative decoding**, **hybrid GDP+DSA prefix caching**, and **fused Metal kernels** at **56–58 tokens/sec** decode on a **64 GB MacBook Pro (M4 Pro)**.

Includes a **production-ready local API server** compatible with **OpenAI Chat Completions** (`/v1/chat/completions`), **OpenAI Responses** (`/v1/responses` for Codex CLI & OpenCode), and **Anthropic Messages** (`/v1/messages` for **Claude Code**, including screenshots/images).

## Highlights
- **56.2–57.7 tok/s** decode with **fused Metal GDP `H=3` + MTP speculative decoding** (**49.5–52.0 tok/s** without MTP), **2,300+ tok/s** warm multi-turn prefix-cached prefill (**5.9× faster**), **44.8 GB active / 45.0–47.9 GB peak Metal RAM** on **Apple M4 Pro 64 GB**.
- **Full multimodal Pixtral Vision** (`nemochonk_mlx/vision.py`): 30-layer ViT + 2D RoPE + 2×2 `PatchMerger` + VL adapter in **0.94 GB (4-bit)**, wired into CLI (`--image`), OpenAI `image_url`, and Anthropic/Claude Code `image` blocks.
- **Clean SoC / DRY architecture**:
  - `nemochonk_mlx/model.py` — pure MLX implementation of all 40 hybrid blocks (32 GDP `H=3` + 8 NoPE DSA + 28 Shortcut Latent MoE + 3-stream Wide Residuals).
  - `nemochonk_mlx/kernels.py` — fused custom Metal kernels (`gdp_householder` `H=3` **1.67×** at T=1 / **1.32×** at T=4, `clamped_relu2` **1.62×**, `wide_residual_read_rmsnorm` **1.14×**, `gated_group_rms_norm` **1.06×**) with cached scalar buffers & zero shape-dependent shader recompilation.
  - `nemochonk_mlx/mtp.py` — native sequential **Multi-Token Prediction (MTP)** drafter (depth 1–3) with exact hybrid GDP+DSA cache rollback and exact greedy + Leviathan rejection sampling.
  - `nemochonk_mlx/hardware.py` — Apple Silicon hardware-aware auto-tuning (Pro → `depth=1`, Max → `depth=2`, Ultra → `depth=3`) & macOS Jetsam memory guardrail.
  - `nemochonk_mlx/prefix_cache.py` — bounded LRU **Hybrid Prefix Cache** (`GDP + DSA + MTP`, BF16 & 8-bit quantized KV) with `< 1e-4` exact parity across multi-turn conversations.
  - `nemochonk_mlx/vision.py` — 30-layer Pixtral Vision Tower + embedding splicing.
  - `nemochonk_mlx/engine.py` — single-thread Metal worker engine (`NemoChonkEngine`) with 8-bit DSA KV cache (2× lower long-context RAM), `mx.async_eval` GPU/CPU pipelining, Tekken v15 `[THINK]` / `[TOOL_CALLS]` parsing, and instant cancellation.
  - `nemochonk_mlx/server.py` — secure local server exposing `/v1/chat/completions`, `/v1/responses` (Codex / OpenCode), and `/v1/messages` (Anthropic / Claude Code).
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

**Option A — Pre-converted Q3-Mixed + Vision + MTP weights (45.7 GB):**
```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('PaulWCZ/NemoChonk-Nano-95B-A7B-Preview-MLX-Q3-Mixed-Vision-MTP', local_dir='models/nemochonk_q3_mixed')"
```

**Option B — Convert directly from Mistral's official checkpoint:**
```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('mistralai/NemoChonk-Nano-95B-A7B-Preview', local_dir='models/hf_raw')"

# 64 GB Macs (Q3-Mixed, 43.3 GB + 1.46 GB MTP + 0.94 GB Pixtral Vision = 45.7 GB):
.venv/bin/python scripts/convert_nemochonk.py --src models/hf_raw --dst models/nemochonk_q3_mixed --mode q3-mixed
.venv/bin/python scripts/convert_mtp.py --src models/hf_raw --dst models/nemochonk_q3_mixed --mode q3-mixed
.venv/bin/python scripts/convert_vision.py --src models/hf_raw --dst models/nemochonk_q3_mixed --bits 4

# 96/128 GB Macs (native MXFP4 experts + MXFP8 trunk, ~55 GB):
.venv/bin/python scripts/convert_nemochonk.py --src models/hf_raw --dst models/nemochonk_mxfp4_mxfp8 --mode mxfp4-mxfp8
.venv/bin/python scripts/convert_mtp.py --src models/hf_raw --dst models/nemochonk_mxfp4_mxfp8 --mode mxfp4-mxfp8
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

## Benchmarks (Apple M4 Pro · 64 GB Unified Memory · 273 GB/s)

| Mode (`q3-mixed`) | Speed | Details | Peak Metal RAM |
| --- | ---: | --- | ---: |
| Standard decode (`--no-mtp`, v2 baseline) | 49.5 tok/s | 1.00 tok/step | 42.57 GB |
| **Fused GDP `H=3` + MTP `depth=1` (coding, 400 tok)** | **56.2 tok/s** | 1.70 tok/step (69.8% accept) | **45.01 GB** |
| **Multimodal Pixtral Vision + MTP `depth=1` (1097 tok)** | **57.7 tok/s** | 1.88 tok/step (87.5% accept), 172 tok/s ViT+prefill | **47.86 GB** |
| **Multi-turn Hybrid Prefix Cache (367→398 tok)** | **2,303.5 tok/s** | **5.9× faster prefill** (1.048 s → 0.178 s) | **45.01 GB** |

### Measured Metal Micro-Benchmarks (95B shapes)

| Operation | Baseline | Optimized | Speedup | Status |
| --- | ---: | ---: | ---: | --- |
| `gdp_householder` `H=3` T=1 `[1, 1, 24, 64×128]` | 0.305 ms | **0.183 ms** | **1.67×** | Kept (`dy=0.00`) |
| `clamped_relu2` `[1, 10, 4096]` bf16 | 0.251 ms | **0.155 ms** | **1.62×** | Kept |
| `gdp_householder` `H=3` T=4 (MTP verify) | 0.173 ms | **0.131 ms** | **1.32×** | Kept (`dy=0.00`) |
| `wide_residual_read_rmsnorm` `[1, 1, 3, 3072]` | 0.154 ms | **0.136 ms** | **1.14×** | Kept |
| `GDP wqkv_gate` Q4 `[3072 → 18432]` | 0.462 ms (4 GEMMs) | **0.430 ms** (1 GEMM) | **1.07×** | Kept |
| `gated_group_rms_norm` `[1, 1, 1536]` | 0.186 ms | **0.176 ms** | **1.06×** | Kept |
| `GDP Conv1d+SiLU` T=1 `[1, 4, 16896]` | **0.166 ms** (`nn.Conv1d`) | 0.181 ms (compiled dot) | 0.92× | Dropped |

## Tests
```bash
.venv/bin/pytest -v
```
All **26/26 tests pass** on Metal GPU (model parity, all custom Metal kernels including fused GDP `H=3`, MTP exact greedy parity + hybrid rollback + Leviathan rejection sampling, hybrid GDP+DSA+MTP prefix caching, 8-bit DSA KV cache dense & sparse gather, hardware auto-tuning, Pixtral Vision + embedding splicing, 60,861 HF key mapping, all 4 converter presets, OpenAI Chat/Responses & Anthropic/Claude Code SSE endpoints).

## Documentation
- [JOURNAL.md](JOURNAL.md) — Chronological engineering log.
- [docs/architecture.md](docs/architecture.md) — Full Mistral 5 Nano architecture breakdown.

## License
- Code: MIT License (`LICENSE`).
- Weights: **Mistral 5 Ecosystem Open-Weight License**.
