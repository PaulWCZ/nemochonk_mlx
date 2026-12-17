# Technical Architecture — `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano Preview)

Verified directly from `params.json`, safetensors headers (`reference/tensor_specs.json`), and Mistral's official vLLM fork (`mistral/Mistral5-NemoChonk-Preview`).

## 1. Overview
- **Total Parameters**: 95.2B (~6.7B active per token)
- **Hidden Size (`dim`)**: 3072
- **Vocabulary (`vocab_size`)**: 262,144 (Tekken `v15` / `n4-v6`, `tied_embeddings: false`)
- **Native Context Window**: 1,048,576 tokens (1M)
- **Sublayers**: 72 sublayers grouped into **40 decoder blocks**:
  ```
  M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
  ```
  - `M`: **GDP** (Gated DeltaProduct Linear Attention) — 32 blocks
  - `*`: **DSA** (Sparse MQA Full Attention, NoPE) — 8 blocks
  - `-`: **Dense FFN** (`ClampedReLU2FeedForward`, `hidden=12288`) — 4 blocks
  - `E`: **Shortcut Latent MoE** (512 routed experts top-10 + 1 shared expert) — 28 blocks
  - Mixer-only blocks (no FFN): 8 blocks

## 2. Wide Residual Streams (3 streams)
Instead of a single residual stream of width `3072`, the model maintains **3 parallel streams** `(B, T, 3, 3072)`:
- **Init**: `streams = repeat(embed_tokens(input_ids), 3)`
- **Read (`WideResidualReadout`)**:
  $$\text{mix} = \sum_{s=0}^{2} \sigma(\text{read\_logit}_s) \cdot \text{streams}_s, \quad \text{out} = \text{RMSNorm}(\text{mix})$$
- **Write (`WideResidualConnection`)**:
  $$w_s = 2\,\sigma(\text{write\_logit}_s), \quad r_s = 1 - 0.1\,\sigma(-\text{retention\_logit}_s)$$
  $$\text{streams}_s \leftarrow r_s \cdot \text{streams}_s + w_s \cdot \text{update}$$
- **Final Readout**: `wide_residual_readout(streams)` → `norm` (`RMSNorm`) → `lm_head` (FP32 logits).

## 3. Mixer A — GDP Linear Attention (`MistralGDPAttention`)
Gated DeltaProduct with `num_householder = 3`, `n_qk_heads = 24`, `n_v_heads = 24`, `qk_head_dim = 128`, `v_head_dim = 64`, `conv_kernel_size = 4`:
1. Fused projections from `normed_x`:
   - `wqkv_gate` (`3072 → 18432`): `q` (`3072`), `k` (`9216 = 24 × 3 × 128`), `v` (`4608 = 24 × 3 × 64`), `gate` (`1536 = 24 × 64`)
   - `w_decay_beta` (`3072 → 96`): `decay` (`24`), `beta` (`72 = 24 × 3`)
2. **Causal depthwise Conv1d** (kernel size 4, no bias) on `[q, k, v]` followed by `SiLU`.
3. **Log-decay & Beta** (FP32):
   $$g = -\exp(A_{\log}) \cdot \text{softplus}(\text{decay} + \text{dt\_bias}), \quad \beta = \sigma(\text{beta\_logits})$$
4. **3-step Householder Gated Delta Rule** per token:
   - L2-norm on `q` and `k`, scaling `q *= 128 ** -0.5`.
   - Step `h = 0`: applies decay `exp(g)` to recurrent state `S` `[24, 64, 128]`, then updates `(k_0, v_0, beta_0)`.
   - Steps `h = 1, 2`: zero log-decay (`g = 1.0`), updates `(k_h, v_h, beta_h)`.
   - Output read on step `h = 2` with `q`.
5. **Output**: `RMSNormGated(output, gate, group_size=64, norm_before_gate=False, activation="silu")` = `RMSNorm_group(output * silu(gate))` → `wo` (`1536 → 3072`).

## 4. Mixer B — DSA Sparse MQA Full Attention (`MistralSparseMQAAttention`)
- **NoPE** (no RoPE), `n_heads = 16`, `n_kv_heads = 1` (MQA), `head_dim = 256`, `scale = 256 ** -0.5`.
- **DSA Lightning Indexer** (`topk = 2048`, `n_heads = 4`, `head_dim = 128`, `norm_eps = 1e-6`):
  - `q_idx = wq_b(LayerNorm(x))` → `(T, 4, 128)`
  - `k_idx = LayerNorm(wk(x))` → `(T, 128)`
  - `w_idx = weights_proj(x) * (128 ** -0.5 * 4 ** -0.5)` → `(T, 4)`
  - Causal score: $\text{score}_{i, j} = \sum_{h=0}^{3} w_{i,h} \cdot \text{ReLU}(q_{i,h} \cdot k_j)$ → selects `top-2048` causal positions.

## 5. Dense FFN & Shortcut Latent MoE
- **Activation**: `clamped_relu2(x) = relu(16.0 * tanh(x.float() / 16.0)) ** 2` (non-gated: `w1` and `w2` only).
- **Dense FFN (`-`)**: `3072 → 12288 → 3072`.
- **Shortcut Latent MoE (`E`)**:
  - **Routed branch (Shortcut)**: reads residual streams **before** the mixer (`shortcut_moe_reader` + `shortcut_moe_pre_norm`):
    - FP32 router: `scores = sigmoid(gate(shortcut))`, `top-10` on `scores + router_biases`, renormalized weights `× 3.16`.
    - Latent bottleneck: `routed_expert_down_proj` (`3072 → 768`) → 512 experts (`768 → 4096 → 768`, `clamped_relu2`, native **MXFP4**) → `routed_expert_norm` (`RMSNorm(768)`) → `routed_expert_up_proj` (`768 → 3072`).
  - **Shared branch**: reads residual streams **after** the mixer (`ffn_connection` + `ffn_norm`), `ClampedReLU2FeedForward(3072 → 4096 → 3072)`.
  - Joint write: `ffn_connection.write(streams, routed_output + shared_output)`.

## 6. Native Hugging Face Checkpoint Memory Breakdown (63.28 GB)
| Component | Native Format | Size | % |
| --- | --- | ---: | ---: |
| Routed experts (512 × 28 layers) | MXFP4 (`U8` + E8M0 `U8`) | 47.92 GB | 75.7% |
| Attention (GDP + DSA) | BF16 | 5.44 GB | 8.6% |
| Embeddings + LM Head | BF16 | 3.22 GB | 5.1% |
| Norms, routers, latent projs, vision | BF16 / F32 | 2.69 GB | 4.2% |
| Shared experts + Dense FFN | BF16 | 2.14 GB | 3.4% |
| MTP Heads (skipped in v1) | BF16 / MXFP4 | 1.88 GB | 3.0% |
| **Total** | | **63.28 GB** | **100%** |
