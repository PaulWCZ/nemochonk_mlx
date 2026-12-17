"""Unit tests for MistralLarge5MTP and exact hybrid GDP+DSA cache rollback."""

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from nemochonk_mlx.model import Model
from nemochonk_mlx.mtp import MistralLarge5MTP
from tests.test_model import _mini_args


def test_mtp_forward_and_hybrid_cache_rollback_exact_parity():
    """Verifies that verifying K=4 tokens and rolling back to n_keep=2 produces
    bit-exact identical logits to never having processed the 2 rejected tokens.
    """
    mx.random.seed(99)
    args = _mini_args(index_topk=32)
    model = Model(args)
    mtp = MistralLarge5MTP(args)
    mx.eval(model.parameters(), mtp.parameters())

    prompt = mx.array([[1, 4, 9, 12]], dtype=mx.int32)
    draft_block = mx.array([[7, 15, 22, 31]], dtype=mx.int32)
    next_real = mx.array([[88]], dtype=mx.int32)

    # Path A (reference): prompt -> [7, 15] -> [88]
    c_ref = model.make_cache()
    ic_ref = model.make_indexer_caches()
    model(prompt, cache=c_ref, indexer_caches=ic_ref)
    model(draft_block[:, :2], cache=c_ref, indexer_caches=ic_ref)
    logits_ref = model(next_real, cache=c_ref, indexer_caches=ic_ref)
    mx.eval(logits_ref)

    # Path B (speculative verify K=4 + rollback to n_keep=2 -> [88])
    c_spec = model.make_cache()
    ic_spec = model.make_indexer_caches()
    _, h_prompt = model.forward_with_hidden(prompt, cache=c_spec, indexer_caches=ic_spec)

    # Exercise MTP forward on last hidden state
    mtp_cache, mtp_ic = mtp.make_cache()
    e_tok = model.model.embed_tokens(draft_block[:, :1])
    h_mtp = mtp(e_tok, h_prompt[:, -1:, :], cache=mtp_cache, indexer_cache=mtp_ic)
    mtp_logits = model.project_logits(h_mtp)
    mx.eval(mtp_logits)
    assert mtp_logits.shape == (1, 1, args.vocab_size)
    assert not mx.any(mx.isnan(mtp_logits)).item()

    # Verify K=4 tokens with GDP snapshots
    snaps = [[] if spec.is_linear_attention else None for spec in model.model.layer_specs]
    model.forward_with_hidden(
        draft_block, cache=c_spec, indexer_caches=ic_spec, verify_snapshots=snaps
    )

    # Roll back from 4 verified tokens to n_keep=2
    n_keep, n_total = 2, 4
    for spec, c, ic, s in zip(model.model.layer_specs, c_spec, ic_spec, snaps):
        if spec.is_linear_attention:
            assert s is not None and len(s) == n_total
            c[0], c[1] = s[n_keep - 1]
        else:
            assert isinstance(c, KVCache)
            c.offset -= (n_total - n_keep)
            if ic is not None and "k" in ic:
                ic["k"] = ic["k"][:, :, : c.offset, :]

    logits_spec = model(next_real, cache=c_spec, indexer_caches=ic_spec)
    mx.eval(logits_spec)

    max_diff = mx.max(mx.abs(logits_ref - logits_spec)).item()
    assert max_diff < 1e-4, f"Hybrid rollback mismatch: max_diff={max_diff}"


def test_mtp_greedy_end_to_end_exact_parity():
    """Verifies that depth-3 greedy MTP speculative decoding produces the EXACT same
    token sequence as standard 1-token-at-a-time greedy decoding across 18 tokens.
    """
    from nemochonk_mlx.engine import SamplingParams, mtp_speculative_step

    mx.random.seed(123)
    args = _mini_args(index_topk=32)
    model = Model(args)
    mtp = MistralLarge5MTP(args)
    mx.eval(model.parameters(), mtp.parameters())

    prompt_list = [3, 17, 42, 8, 91]
    n_target = 18

    # Path A: standard 1-token greedy decoding
    c_ref = model.make_cache()
    ic_ref = model.make_indexer_caches()
    logits = model(mx.array([prompt_list], dtype=mx.int32), cache=c_ref, indexer_caches=ic_ref)
    tok = int(mx.argmax(logits[0, -1], axis=-1).item())
    ref_tokens = [tok]
    for _ in range(n_target - 1):
        logits = model(mx.array([[tok]], dtype=mx.int32), cache=c_ref, indexer_caches=ic_ref)
        tok = int(mx.argmax(logits[0, -1], axis=-1).item())
        ref_tokens.append(tok)

    # Path B: depth-3 MTP speculative decoding
    c_spec = model.make_cache()
    ic_spec = model.make_indexer_caches()
    mtp_cache, mtp_ic = mtp.make_cache()
    params = SamplingParams(temperature=0.0, max_tokens=n_target)

    logits, hidden = model.forward_with_hidden(
        mx.array([prompt_list], dtype=mx.int32), cache=c_spec, indexer_caches=ic_spec
    )
    tok_0 = int(mx.argmax(logits[0, -1], axis=-1).item())
    spec_tokens = [tok_0]

    mtp_prefill_ids = mx.array([prompt_list[1:] + [tok_0]], dtype=mx.int32)
    cur_mtp_h = mtp(
        model.model.embed_tokens(mtp_prefill_ids),
        hidden,
        cache=mtp_cache,
        indexer_cache=mtp_ic,
    )[:, -1:, :]
    last_tok = tok_0

    while len(spec_tokens) < n_target:
        step_depth = min(3, n_target - len(spec_tokens))
        accepted, last_tok, cur_mtp_h, _ = mtp_speculative_step(
            model=model,
            mtp=mtp,
            cache=c_spec,
            idx_cache=ic_spec,
            mtp_cache=mtp_cache,
            mtp_ic=mtp_ic,
            last_tok_id=last_tok,
            cur_mtp_h=cur_mtp_h,
            params=params,
            depth=step_depth,
        )
        spec_tokens.extend(accepted)

    spec_tokens = spec_tokens[:n_target]
    assert spec_tokens == ref_tokens, (
        f"Greedy MTP diverged!\nref ={ref_tokens}\nspec={spec_tokens}"
    )

    # Verify MTP cache offset stays aligned with target DSA KVCache offset
    dsa_caches = [c for c in c_spec if isinstance(c, KVCache)]
    assert dsa_caches and mtp_cache.offset == dsa_caches[0].offset


def test_mtp_stochastic_rejection_sampling_alignment():
    """Verifies stochastic Leviathan rejection sampling (temp/min_p/top_p) runs cleanly
    and keeps target DSA cache and MTP cache offsets strictly aligned.
    """
    from nemochonk_mlx.engine import SamplingParams, mtp_speculative_step

    mx.random.seed(7)
    args = _mini_args(index_topk=32)
    model = Model(args)
    mtp = MistralLarge5MTP(args)
    mx.eval(model.parameters(), mtp.parameters())

    prompt_list = [5, 11, 29, 64]
    c_spec = model.make_cache()
    ic_spec = model.make_indexer_caches()
    mtp_cache, mtp_ic = mtp.make_cache()
    params = SamplingParams(temperature=0.8, min_p=0.01, top_p=0.95, max_tokens=20)

    logits, hidden = model.forward_with_hidden(
        mx.array([prompt_list], dtype=mx.int32), cache=c_spec, indexer_caches=ic_spec
    )
    tok_0 = int(mx.argmax(logits[0, -1], axis=-1).item())
    mtp_prefill_ids = mx.array([prompt_list[1:] + [tok_0]], dtype=mx.int32)
    cur_mtp_h = mtp(
        model.model.embed_tokens(mtp_prefill_ids),
        hidden,
        cache=mtp_cache,
        indexer_cache=mtp_ic,
    )[:, -1:, :]
    last_tok = tok_0

    produced = [tok_0]
    for _ in range(5):
        accepted, last_tok, cur_mtp_h, n_acc = mtp_speculative_step(
            model=model,
            mtp=mtp,
            cache=c_spec,
            idx_cache=ic_spec,
            mtp_cache=mtp_cache,
            mtp_ic=mtp_ic,
            last_tok_id=last_tok,
            cur_mtp_h=cur_mtp_h,
            params=params,
            depth=3,
        )
        assert 0 <= n_acc <= 3
        assert len(accepted) == n_acc + 1
        assert all(0 <= t < args.vocab_size for t in accepted)
        produced.extend(accepted)

    dsa_caches = [c for c in c_spec if isinstance(c, KVCache)]
    assert mtp_cache.offset == dsa_caches[0].offset
    assert mtp_cache.offset == len(prompt_list) + len(produced) - 1
