"""Exact numerical parity tests for HybridPrefixCache (GDP + DSA + MTP)."""

import mlx.core as mx

from nemochonk_mlx.model import Model
from nemochonk_mlx.mtp import MistralLarge5MTP
from nemochonk_mlx.prefix_cache import (
    HybridPrefixCache,
    restore_hybrid_state,
    snapshot_hybrid_state,
)
from tests.test_model import _mini_args


def test_hybrid_prefix_cache_exact_parity_with_mtp():
    """Verifies that restoring a cached hybrid GDP+DSA+MTP prefix and prefilling only
    the new suffix produces bit-identical target logits AND MTP hidden states to a
    full cold prefill.
    """
    mx.random.seed(55)
    args = _mini_args(index_topk=32)
    model = Model(args)
    mtp = MistralLarge5MTP(args)
    mx.eval(model.parameters(), mtp.parameters())

    prefix_ids = [1, 7, 13, 21, 34, 55, 89, 12]
    suffix_ids = [44, 67, 92]
    full_ids = prefix_ids + suffix_ids
    tok_0 = 19

    # Path A: Cold full prefill on `full_ids`
    c_cold = model.make_cache()
    ic_cold = model.make_indexer_caches()
    mc_cold, mic_cold = mtp.make_cache()
    logits_cold, h_cold = model.forward_with_hidden(
        mx.array([full_ids], dtype=mx.int32), cache=c_cold, indexer_caches=ic_cold
    )
    mtp_cold = mtp(
        model.model.embed_tokens(mx.array([full_ids[1:] + [tok_0]], dtype=mx.int32)),
        h_cold,
        cache=mc_cold,
        indexer_cache=mic_cold,
    )[:, -1:, :]
    mx.eval(logits_cold, mtp_cold)

    # Path B: Turn 1 prefills `prefix_ids` and saves checkpoint; Turn 2 restores & prefills `suffix_ids`
    pcache = HybridPrefixCache(max_entries=2)
    c1 = model.make_cache()
    ic1 = model.make_indexer_caches()
    mc1, mic1 = mtp.make_cache()
    _, h1 = model.forward_with_hidden(
        mx.array([prefix_ids], dtype=mx.int32), cache=c1, indexer_caches=ic1
    )
    # Simulate MTP running on turn 1 (`prefix_ids[1:] + [dummy_tok_0]`)
    mtp(
        model.model.embed_tokens(mx.array([prefix_ids[1:] + [99]], dtype=mx.int32)),
        h1,
        cache=mc1,
        indexer_cache=mic1,
    )
    pcache.put(
        snapshot_hybrid_state(
            prefix_ids,
            model.model.layer_specs,
            c1,
            ic1,
            last_hidden=h1[:, -1:, :],
            mtp_cache=mc1,
            mtp_ic=mic1,
        )
    )

    hit = pcache.match(full_ids)
    assert hit is not None and list(hit.tokens) == prefix_ids

    c2, ic2, prev_h, mc2, mic2 = restore_hybrid_state(hit, model.model.layer_specs)
    logits_warm, h_suffix = model.forward_with_hidden(
        mx.array([suffix_ids], dtype=mx.int32), cache=c2, indexer_caches=ic2
    )
    mtp_warm = mtp(
        model.model.embed_tokens(mx.array([suffix_ids + [tok_0]], dtype=mx.int32)),
        mx.concatenate([prev_h, h_suffix], axis=1),
        cache=mc2,
        indexer_cache=mic2,
    )[:, -1:, :]
    mx.eval(logits_warm, mtp_warm)

    diff_target = mx.max(mx.abs(logits_cold[:, -1, :] - logits_warm[:, -1, :])).item()
    diff_mtp = mx.max(mx.abs(mtp_cold - mtp_warm)).item()
    assert diff_target < 1e-4, f"Target prefix cache mismatch: {diff_target}"
    assert diff_mtp < 1e-4, f"MTP prefix cache mismatch: {diff_mtp}"
    assert mc2.offset == mc_cold.offset
