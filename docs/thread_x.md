# X Thread (English) — Mistral 5 Nano 95B Locally on a MacBook Pro (Day-0 MLX)

> Tone: human, direct, zero buzzwords, no heavy jargon in post 1.

---

### Post 1 (Hook — accessible to everyone)
**Visual**: `assets/plates/plate_01_hero.png` *(or a 15s screen recording of the live dashboard `dashboard/server.py` streaming at 52 tok/s)*

> Mistral dropped a new 95B model today (NemoChonk Nano), built to run on an H100/H200 datacenter GPU.
>
> I wanted to see if we could get it running tonight on my MacBook Pro (M4 Pro, 64 GB), completely offline, without waiting for upstream support.
>
> A few hours later: **52 tokens/sec**, 100% local, using 42.6 GB of memory.
>
> Here is how we got there (and what broke along the way) 🧵

---

### Post 2 (The memory problem — simple & concrete)
**Visual**: `assets/plates/plate_02_memory.png`

> First wall: the raw checkpoint is **63.3 GB** on disk. On a 64 GB Mac where macOS and the GPU share memory, that simply doesn't fit.
>
> The trick is that out of 95.2B parameters, the model only activates ~6.7B per token across 512 experts.
>
> So we wrote a streaming converter (under 3 GB RAM peak, 2m 47s total):
> - 512 routed experts → 3-bit
> - attention, shared experts & embeddings → 4-bit
> - vision encoder & auxiliary heads stripped for this text-only v1
>
> Footprint dropped to **42.6 GB** on Metal. Zero swap, 8.7s load time.

---

### Post 3 (Under the hood — for the curious)
> Since the model just came out, no MLX engine supported it yet. We read Mistral's reference vLLM fork and implemented the architecture from scratch in MLX:
>
> - 40 hybrid blocks (32 Gated DeltaProduct linear attention + 8 NoPE sparse attention)
> - 3 parallel wide residual streams
> - Shortcut Latent MoE (reads the residual before the attention block, bottlenecks 3072 → 768)
>
> Nice surprise: Mistral's native MXFP4 weights are bit-for-bit compatible with MLX's `mxfp4`. On a 96 or 128 GB Mac, the same converter loads them natively with zero re-quantization.

---

### Post 4 (What actually sped it up — and what we threw away)
**Visual**: `assets/plates/plate_03_benchmarks.png`

> Instead of guessing, we micro-benchmarked every optimization at real 95B shapes on the M4 Pro:
>
> - Custom Metal kernel for `clamped_relu2`: **1.62× faster**
> - Custom Metal kernel for gated group RMSNorm: **1.06× faster**
> - Fusing 4 GDP projections into 1 GEMM: **1.07× faster**
> - Our "fast" compiled 1D conv for decode: **0.92×** (slower than stock `nn.Conv1d` 😅) → dropped it.
>
> Plus 3 real snags caught on the way: Tekken v15 crashing `mistral-common 1.9`, `safe_open` rejecting `bfloat16` (replaced with 35 lines of pure-Python `mmap`), and a subtle `norm_before_gate=False` order in GDP.

---

### Post 5 (What's next + links)
> At 52 tok/s, we're already sitting around 75–80% of the M4 Pro's memory bandwidth ceiling (273 GB/s).
>
> The next real jump isn't rewriting this in Rust or C++ — it's wiring up Mistral's native Multi-Token Prediction (MTP, depth 3), which is already trained and sitting inside the checkpoint. That could push local decode to **80–100 tok/s**.
>
> Code, custom Metal kernels, streaming converter, and full engineering log on GitHub: https://github.com/PaulWCZ/nemochonk_mlx
> Ready-to-run 64 GB Mac weights (Q3-Mixed) on Hugging Face: https://huggingface.co/PAULWTCZ/NemoChonk-Nano-95B-A7B-Preview-MLX-Q3-Mixed
>
> Happy to collaborate if anyone wants to turn this into an `mlx-lm` PR or test the native MXFP4 preset on 96/128 GB Macs!
