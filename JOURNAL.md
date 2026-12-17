# Engineering Log — Porting NemoChonk-Nano-95B-A7B-Preview to MLX

> Chronological log documenting every experiment, measurement, bug caught, and optimization while porting `mistralai/NemoChonk-Nano-95B-A7B-Preview` to Apple Silicon (MLX) on release day.

---

## Step 0 — Hardware & Environment (December 17, 2026)

### Target Machine
- **Chip**: Apple M4 Pro (273 GB/s memory bandwidth)
- **Unified Memory**: 64 GB (`68,719,476,736` bytes)
- **Available Disk**: ~324 GB

### Software Stack (`uv` venv)
- Python 3.11.15
- `mlx==0.32.5` + `mlx-metal==0.32.5` (`Device(gpu, 0)`)
- `mlx-lm==0.32.2`
- `mistral-common==1.13.1` (upgraded from `1.9.1`, see Step 4)
- `safetensors==0.8.0`, `pytest==9.2.0`

---

## Step 1 — Inspecting the Hugging Face Checkpoint & Mistral's vLLM Fork

### Actions
1. Downloaded lightweight metadata (`params.json`, `HF_README.md`, `consolidated.safetensors.index.json`) without pulling the 63 GB shards.
2. Shallow-cloned Mistral's official reference fork (`mistral/Mistral5-NemoChonk-Preview`).
3. Inspected JSON headers of all 4 safetensors shards via HTTP `Range` requests (`scripts/inspect_hf_headers.py`) → analyzed all **60,861 tensors** in ~1 second.

### Key Findings
- **Hybrid architecture** (72 sublayers → **40 decoder blocks**):
  - **32 GDP blocks** (*Gated DeltaProduct* linear attention, `num_householder=3`, causal depthwise Conv1d kernel 4, `RMSNormGated` with `norm_before_gate=False`).
  - **8 DSA blocks** (*Sparse MQA Full Attention*, **NoPE** without RoPE, 16 Q heads, 1 KV head, `head_dim=256`, + top-2048 Lightning Indexer with 4 heads of `head_dim=128`).
  - **Wide Residual Streams**: 3 parallel residual streams `(B, T, 3, 3072)` with learned read, write, and retention gates (`max_forget=0.1`).
  - **28 Shortcut Latent MoE blocks**: the routed branch reads the residual streams **before** the mixer, projects into a 768-dim latent bottleneck (`3072 → 768 → 512 experts [4096] → 768 → 3072`, top-10, non-gated `clamped_relu2`, native MXFP4 weights). In parallel, 1 shared expert reads **after** the mixer.
  - **4 Dense FFN blocks** (`3072 → 12288 → 3072`) and **8 mixer-only blocks**.
- **Exact checkpoint memory breakdown (63.28 GB)**:
  - Routed experts MXFP4 (`U8` + E8M0 `U8`): **47.92 GB (75.7%)**
  - GDP + DSA attention (BF16): **5.44 GB (8.6%)**
  - Embeddings + LM Head (BF16): **3.22 GB (5.1%)**
  - Norms, routers, latent projections, vision (BF16/F32): **2.69 GB (4.2%)**
  - Shared experts + Dense FFN (BF16): **2.14 GB (3.4%)**
  - MTP heads (skipped in v1): **1.88 GB (3.0%)**
- **Nice surprise #1**: all non-expert weights are already stored in pure **BF16** (the `qscale_weight` tensors are only used by vLLM to quantize on-the-fly to MXFP8 on Hopper/Blackwell).
- **Nice surprise #2 (verified experimentally)**: Mistral's native **MXFP4** layout (packed E2M1 nibbles in `uint8` + E8M0 `uint8` scales per 32 elements) is **100% bit-for-bit compatible** with MLX's `mx.dequantize(..., mode="mxfp4")` via a simple `.view(np.uint32)`.

---

## Step 2 — Full MLX Implementation (`nemochonk_mlx/`)

### Modules Created
- `nemochonk_mlx/config.py`: `params.json` parser, hybrid layer pattern & `dsa.sharing` resolver.
- `nemochonk_mlx/kernels.py`: custom Metal kernels (`clamped_relu2_metal`, `gated_group_rms_norm_metal`) and `@mx.compile` wide residual ops.
- `nemochonk_mlx/model.py`: full model using MLX's Metal `gated_delta_kernel`, `SwitchLinear` / `QuantizedSwitchLinear`, and fused GEMM projections.
- `nemochonk_mlx/weights.py`: exact key mapper covering all 60,861 HF tensors.
- `nemochonk_mlx/loader.py`: strict loader with automatic quantization structure setup (`mxfp4`, `mxfp4-q4`, `q3-mixed`).

### Subtle Traps Avoided by Reading vLLM Reference Code
1. **`RMSNormGated(..., norm_before_gate=False)`**: in GDP layers, the exact order is `RMSNorm(x * silu(gate))`, not `RMSNorm(x) * silu(gate)`.
2. **Householder expansion (`H=3`)**: only step `0` applies the token's decay `g` (steps `1` and `2` have `g = 1.0`, i.e., zero log-decay), and only the final step `2` reads the state with `q`.
3. **Shortcut MoE**: the routed branch reads the residual streams **before** the mixer (`shortcut_moe_reader`), whereas the shared expert reads **after** the mixer (`ffn_connection`).

---

## Step 3 — Unit Tests & Parity Verification (`tests/`)

### Issues Caught During Testing
1. Initial manual count of the 72-char pattern gave 37 blocks / 31 MoE; the automated test on `params.json` caught the exact count: **40 blocks** (32 GDP, 8 DSA, 28 MoE, 4 dense FFN, 8 mixer-only).
2. `pytest` tried collecting tests inside the cloned `reference/vllm_repo/` → fixed via `testpaths = ["tests"]` in `pyproject.toml`.

### Results (11/11 passing on Metal GPU in 1.5s)
- Config parsing, `clamped_relu2`, wide residual read/write.
- Prefill vs token-by-token decode parity (`< 1e-3`) for both dense DSA (`S <= topk`) and sparse DSA (`S > topk`).
- Custom Metal kernels numerical parity in FP32 and BF16.
- MXFP4 and Q3-mixed quantized MoE forward pass.
- 100% of the 60,861 real HF tensor keys mapped or explicitly filtered.
- End-to-end streaming conversion + `strict=True` reload on a synthetic Mistral MXFP4 checkpoint.

---

## Step 4 — Streaming Converter, Tekken v15 & Metal Micro-Benchmarks

### Tokenizer Incident (`tekken.json` v15)
- **Failure**: `mistral-common==1.9.1` raised `ValueError: Unknown version: v15 in tekken.json`.
- **Root cause**: Mistral's vLLM fork pins `mistral-common==1.13.0`.
- **Fix**: upgraded to `mistral-common==1.13.1` → `tekken.json` loads cleanly and encodes `{"reasoning_effort": "high"}` automatically.

### Metal Micro-Benchmarks at Real 95B Shapes (`scripts/benchmark_kernels.py`)

| Operation (95B shapes, `bf16` / `Q4`) | Baseline | Optimized | Speedup | Decision |
| --- | ---: | ---: | ---: | --- |
| `clamped_relu2` `[1, 10, 4096]` | 0.251 ms | **0.155 ms** (Custom Metal kernel) | **1.62×** | **Kept** (~5.8 ms/tok saved) |
| `gated_group_rms_norm` `[1, 1, 1536]` | 0.186 ms | **0.176 ms** (Metal `simd_sum`) | **1.06×** | **Kept** (+ FP32 internal accuracy) |
| `GDP wqkv_gate` Q4 `[3072 → 18432]` | 0.462 ms (4 GEMMs) | **0.430 ms** (1 fused GEMM) | **1.07×** | **Kept** (128 launches saved/tok) |
| `GDP Conv1d+SiLU` T=1 `[1, 4, 16896]` | **0.166 ms** (`nn.Conv1d`) | 0.181 ms (compiled dot) | 0.92× | **Dropped** (`nn.Conv1d` is faster) |

---

## Step 5 — Full 95B Download & Streaming Conversion

- **Download**: 63.3 GB pulled in **22m 48s** via `hf-xet`.
- **Conversion Incident**: `safetensors.safe_open(..., framework="mlx")` failed with `TypeError: data type 'bfloat16' not understood`.
  - **Fix**: replaced with a 35-line pure-Python `MmapSafetensorsReader` reading raw `mmap` slices (`uint16 → mx.bfloat16`). Zero extra RAM overhead.
- **Result**: converted all 95.2B parameters (28,672 routed experts MXFP4 → Q3-affine + fused Q4 GEMMs) in **2m 47s (166.3 s)** with `< 3 GB` peak RAM → **43.30 GB** across 11 shards.

---

## Step 6 — Real Inference Results on Apple M4 Pro 64 GB

### First-Load Snag
- `strict=True` caught 702 extra vision tensors (`vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm.*`, `vision_language_adapter.*`) that lacked the `mm_embeddings.` prefix — **0 missing text parameters**. Filtered them in `weights.py` and `loader.py` (-0.9 GB RAM).

### Measured Performance (M4 Pro 64 GB)

| Test (`q3-mixed`) | Load Time | Metal RAM (active / peak) | Sustained Decode | Output Quality |
| --- | ---: | ---: | ---: | --- |
| **Test 1** — Primes < 100 (`low`, 115 tok) | **9.1 s** | 42.36 GB / **42.59 GB** | **49.9 tok/s** | Exact (`25`, verified list in CoT) |
| **Test 2** — Manacher Algorithm (`low`, 400 tok) | **8.7 s** | 42.36 GB / **42.66 GB** | **52.0 tok/s** | Coherent algorithmic reasoning |

### Next Optimization Levers
- At 52 tok/s on M4 Pro (273 GB/s), we are already at **~75–80% of the memory-bandwidth ceiling**.
- Biggest next jump: enabling Mistral's native **MTP speculative decoding (depth=3)** (already trained in the checkpoint) → potential **80–100 tok/s** locally.

---

## Phase 11 — Native MTP Speculative Decoding & Bandwidth Profiling (v3)

Implemented Mistral 5's sequential **Multi-Token Prediction (MTP)** head (`nemochonk_mlx/mtp.py`, `scripts/convert_mtp.py`) matching the reference vLLM implementation (`MistralLarge5MTP`):
- Single-stream Sparse MQA (with DSA Lightning Indexer) + Shortcut Latent MoE (512 experts), sharing `embed_tokens` and `lm_head` with the target model.
- Added exact hybrid cache rollback (`rollback_hybrid_cache`): GDP linear-attention layers snapshot `(conv_state, ssm_state)` per verified token so rejected drafts roll back bit-exactly (`< 1e-4` parity), while DSA layers decrement `KVCache.offset` and trim `indexer_cache["k"]`.
- Implemented both exact greedy verification (18-token bit-exact parity unit test passing) and exact Leviathan stochastic rejection sampling (`temperature`, `min_p`, `top_p`), with zero CPU syncs across draft steps and `mx.async_eval` overlap on the MTP refresh.

### Measured M4 Pro (273 GB/s) Bandwidth Profile & MTP Depth Sweep

| Operation / Mode | Measured | Notes |
| --- | ---: | --- |
| Target forward `T=1` (unpipelined) | 23.05 ms | 10 experts/layer |
| Target forward `T=2` (with GDP snaps) | 28.23 ms | +5.2 ms (+22% vs T=1) |
| Target forward `T=3` (with GDP snaps) | 33.68 ms | +10.6 ms (+46% vs T=1) |
| Target forward `T=4` (with GDP snaps) | 39.59 ms | +16.5 ms (+72% vs T=1; ~3× distinct experts) |
| MTP `T=1 + lm_head` | 2.70 ms | Single-layer drafter |
| Standard decode (`--no-mtp`, 400 tok) | 49.5 tok/s | 42.57 GB peak RAM |
| **MTP `depth=1` Q3-Mixed (`temp=0.0`)** | **54.3 tok/s** | 1.68 tok/step (`d1=66.7%`), 44.05 GB RAM |
| **MTP `depth=1` Q3-Mixed (`temp=0.7`)** | **53.6 tok/s** | 1.72 tok/step (`d1=72.4%`), 44.03 GB RAM |
| MTP `depth=1` MXFP4-MXFP8 (`temp=0.0`) | 52.3 tok/s | 1.62 tok/step (`d1=62.2%`), 44.37 GB RAM (dropped in favor of Q3-Mixed) |
| MTP `depth=2` Q3-Mixed (`temp=0.0`) | 52.0 tok/s | 2.06 tok/step (`d1=66.0% d2=39.2%`) |
| MTP `depth=3` Q3-Mixed (`temp=0.0`) | 48.5 tok/s | 2.31 tok/step (`d1=64.4% d2=40.2% d3=25.3%`) |

**Key takeaway:** On 512-expert MoE models at 273 GB/s (M4 Pro), `depth=1` is the bandwidth-optimal sweet spot (+8–10% wall-clock speedup, 44.0 GB peak RAM). Higher depths (`--mtp-depth 2` / `3`) are exposed for higher-bandwidth M3/M4 Max & Ultra machines. All **19/19** pytest tests pass.

---

## Phase 12 — Fused Metal GDP H=3 Kernel, Hybrid Prefix Caching & Pixtral Vision (v4)

Implemented three zero-quality-loss upgrades:
1. **Fused Metal GDP `H=3` Householder Kernel** (`nemochonk_mlx/kernels.py:gdp_householder_metal`):
   - Eliminates `zeros_q`/`ones_g`/`T*H` tensor expansion and executes decay + all 3 Householder updates + output projection in GPU registers (`simd_sum`, coalesced 32-thread loads) in 1 Metal kernel launch per layer (including a snapshot-writing variant for MTP verification).
   - Micro-benchmarked at 95B shapes (`Hk=12, Hv=24, Dk=128, Dv=64, H=3`): **1.67× faster at T=1** (`0.305 ms → 0.183 ms`, `dy=0.00`), **1.32× at T=4** (`0.173 ms → 0.131 ms`), **1.20× at T=64** (`0.252 ms → 0.211 ms`).
   - End-to-end decode jumped from **54.3 tok/s → 56.2 tok/s** (coding, 400 tok) and **57.7 tok/s** (multimodal).
2. **Hybrid GDP + DSA + MTP Prefix Caching** (`nemochonk_mlx/prefix_cache.py`):
   - Bounded LRU (`max_entries=2`) snapshotting target GDP recurrent states, DSA KV+indexer caches, and MTP KV cache at `len(prompt_ids)-1`.
   - Verified `< 1e-4` parity on target logits & MTP hidden states; measured **5.9× prefill speedup** on multi-turn chat (`367 → 398` tokens: `1.048 s → 0.178 s`, **2,303.5 tok/s** effective).
3. **30-Layer Pixtral Vision Tower** (`nemochonk_mlx/vision.py`, `scripts/convert_vision.py`):
   - Converted all 276 vision tensors (`patch_conv`, 30 ViT blocks with 2D RoPE, channel-major 2×2 `PatchMerger`, GeLU-approx VL adapter) to **0.94 GB (4-bit affine)**.
   - Wired into `NemoChonkEngine`, OpenAI `image_url`, Anthropic/Claude Code `image` blocks, and CLI `--image`. Verified accurate OCR on a real dashboard screenshot (`1097 tok @ 172.0 tok/s`, decode `57.7 tok/s`, peak RAM `47.86 GB`).
4. Raised default `max_tokens` to **16,384** (ceiling `131,072`) for long-horizon tasks. All **23/23** pytest tests pass.

---

## Phase 13 — Hardware Auto-Tuning, Jetsam Guardrail, 8-bit DSA KV Cache & OpenAI `/v1/responses` (v5)

- **Hardware-aware auto-tuning & macOS Jetsam guardrail** (`nemochonk_mlx/hardware.py`): reads `mx.device_info()` at startup to pick bandwidth-optimal `mtp_depth` (`1` on Pro/Base, `2` on Max, `3` on Ultra) and prefix-cache slots (`1/2/4` by RAM tier), and automatically evicts prefix snapshots when active Metal memory approaches 88% of `max_recommended_working_set_size`.
- **8-bit Quantized DSA KV Cache** (`QuantizedKVCache(group_size=64, bits=8)`, enabled by default via `--kv-bits 8`): cuts long-context KV cache memory by 2× on the 8 DSA layers while gathering only the `top-2048` selected indices in 8-bit before dequantizing (`O(1)` compute at arbitrary context length), with full `HybridPrefixCache` snapshot/restore support.
- **OpenAI `/v1/responses` API** (`nemochonk_mlx/server.py`): full sync + SSE streaming (`response.created`, `response.reasoning_summary_text.delta`, `response.output_text.delta`, `response.completed`) for Codex CLI & OpenCode.
- All **26/26** pytest tests pass.
