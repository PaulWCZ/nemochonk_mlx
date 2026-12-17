"""Exact hybrid GDP + DSA + MTP prefix cache for multi-turn conversations.

Unlike pure-KV models (where any prefix can be sliced arbitrarily), Gated DeltaProduct
(GDP) linear-attention layers maintain recurrent `(conv_state, ssm_state)` tensors that
only exist at saved checkpoints. This module stores lightweight LRU checkpoints at turn
boundaries so multi-turn chats (Claude Code, Cursor, dashboard) skip re-prefilling the
shared conversation prefix with exact numerical parity.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache


@dataclass
class _KVCacheSnap:
    keys: Any
    values: Any
    offset: int
    bits: Optional[int] = None
    group_size: int = 64


@dataclass
class PrefixSnapshot:
    tokens: Tuple[int, ...]
    target_cache: List[Any]
    idx_cache: List[Optional[Dict[str, mx.array]]]
    last_hidden: Optional[mx.array] = None
    mtp_cache: Optional[_KVCacheSnap] = None
    mtp_ic_k: Optional[mx.array] = None


def _snapshot_kv(c: Any, trim_to: Optional[int] = None) -> _KVCacheSnap:
    off = c.offset if trim_to is None else min(c.offset, trim_to)
    is_q = isinstance(c, QuantizedKVCache)
    if c.keys is None or off <= 0:
        return _KVCacheSnap(
            keys=None,
            values=None,
            offset=0,
            bits=c.bits if is_q else None,
            group_size=c.group_size if is_q else 64,
        )
    if is_q:
        return _KVCacheSnap(
            keys=tuple(mx.array(x[..., :off, :]) for x in c.keys),
            values=tuple(mx.array(x[..., :off, :]) for x in c.values),
            offset=off,
            bits=c.bits,
            group_size=c.group_size,
        )
    # Slice tightly to `off` so cached snapshots don't hold padded allocation chunks
    return _KVCacheSnap(
        keys=mx.array(c.keys[..., :off, :]),
        values=mx.array(c.values[..., :off, :]),
        offset=off,
    )


def _restore_kv(snap: _KVCacheSnap) -> Any:
    if snap.bits is not None:
        c = QuantizedKVCache(group_size=snap.group_size, bits=snap.bits)
        if snap.keys is not None and snap.offset > 0:
            c.keys = tuple(mx.array(x) for x in snap.keys)
            c.values = tuple(mx.array(x) for x in snap.values)
            c.offset = snap.offset
        return c
    c = KVCache()
    if snap.keys is not None and snap.offset > 0:
        c.keys = mx.array(snap.keys)
        c.values = mx.array(snap.values)
        c.offset = snap.offset
    return c


def snapshot_hybrid_state(
    tokens: List[int],
    layer_specs,
    cache: List[Any],
    idx_cache: List[Optional[Dict[str, mx.array]]],
    last_hidden: Optional[mx.array] = None,
    mtp_cache: Optional[KVCache] = None,
    mtp_ic: Optional[Dict[str, mx.array]] = None,
) -> PrefixSnapshot:
    """Capture an immutable snapshot of target hybrid caches (and optional MTP cache at len(tokens)-1)."""
    t_snap: List[Any] = []
    ic_snap: List[Optional[Dict[str, mx.array]]] = []

    for spec, c, ic in zip(layer_specs, cache, idx_cache):
        if spec.is_linear_attention:
            c0 = mx.array(c[0]) if c[0] is not None else None
            c1 = mx.array(c[1]) if c[1] is not None else None
            t_snap.append((c0, c1))
            ic_snap.append(None)
        else:
            kv_s = _snapshot_kv(c)
            t_snap.append(kv_s)
            if ic is not None and "k" in ic and kv_s.offset > 0:
                ic_snap.append({"k": mx.array(ic["k"][:, :, : kv_s.offset, :])})
            else:
                ic_snap.append({} if ic is not None else None)

    mtp_snap = None
    mtp_ic_k = None
    if mtp_cache is not None and len(tokens) > 1:
        mtp_off = len(tokens) - 1
        mtp_snap = _snapshot_kv(mtp_cache, trim_to=mtp_off)
        if mtp_ic is not None and "k" in mtp_ic and mtp_snap.offset > 0:
            mtp_ic_k = mx.array(mtp_ic["k"][:, :, : mtp_snap.offset, :])

    lh = mx.array(last_hidden) if last_hidden is not None else None
    return PrefixSnapshot(
        tokens=tuple(tokens),
        target_cache=t_snap,
        idx_cache=ic_snap,
        last_hidden=lh,
        mtp_cache=mtp_snap,
        mtp_ic_k=mtp_ic_k,
    )


def restore_hybrid_state(
    snap: PrefixSnapshot, layer_specs
) -> Tuple[
    List[Any],
    List[Optional[Dict[str, mx.array]]],
    Optional[mx.array],
    Optional[KVCache],
    Optional[Dict[str, mx.array]],
]:
    """Reconstruct fresh mutable MLX caches from a saved `PrefixSnapshot`."""
    cache: List[Any] = []
    idx_cache: List[Optional[Dict[str, mx.array]]] = []

    for spec, cs, ics in zip(layer_specs, snap.target_cache, snap.idx_cache):
        if spec.is_linear_attention:
            ac = ArraysCache(size=2)
            ac[0] = mx.array(cs[0]) if cs[0] is not None else None
            ac[1] = mx.array(cs[1]) if cs[1] is not None else None
            cache.append(ac)
            idx_cache.append(None)
        else:
            cache.append(_restore_kv(cs))
            if ics is not None and "k" in ics:
                idx_cache.append({"k": mx.array(ics["k"])})
            else:
                idx_cache.append({} if ics is not None else None)

    mtp_cache = _restore_kv(snap.mtp_cache) if snap.mtp_cache is not None else None
    mtp_ic: Optional[Dict[str, mx.array]] = None
    if mtp_cache is not None:
        mtp_ic = {"k": mx.array(snap.mtp_ic_k)} if snap.mtp_ic_k is not None else {}

    lh = mx.array(snap.last_hidden) if snap.last_hidden is not None else None
    return cache, idx_cache, lh, mtp_cache, mtp_ic


class HybridPrefixCache:
    """Bounded LRU store of hybrid GDP+DSA+MTP prefix checkpoints."""

    def __init__(self, max_entries: int = 2):
        self.max_entries = max(1, max_entries)
        self._store: "OrderedDict[Tuple[int, ...], PrefixSnapshot]" = OrderedDict()

    def match(self, prompt_ids: List[int]) -> Optional[PrefixSnapshot]:
        """Return the longest cached snapshot that is a strict prefix of `prompt_ids`."""
        n = len(prompt_ids)
        best_key: Optional[Tuple[int, ...]] = None
        best_len = 0
        for key in self._store:
            klen = len(key)
            if 0 < klen < n and klen > best_len:
                if tuple(prompt_ids[:klen]) == key:
                    best_key = key
                    best_len = klen
        if best_key is None:
            return None
        self._store.move_to_end(best_key)
        return self._store[best_key]

    def put(self, snap: PrefixSnapshot) -> None:
        if not snap.tokens:
            return
        self._store[snap.tokens] = snap
        self._store.move_to_end(snap.tokens)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()
