"""Unit tests for v5 features: hardware auto-tuning, 8-bit DSA KV cache, and /v1/responses API."""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import mlx.core as mx

from nemochonk_mlx.hardware import detect_hardware_profile
from nemochonk_mlx.model import Model
from nemochonk_mlx.prefix_cache import (
    HybridPrefixCache,
    restore_hybrid_state,
    snapshot_hybrid_state,
)
from nemochonk_mlx.server import make_handler
from tests.test_model import _mini_args
from tests.test_server import FakeEngine


def test_hardware_profile_auto_tuning():
    pro = detect_hardware_profile({
        "device_name": "Apple M4 Pro",
        "memory_size": 64 * 1024**3,
        "max_recommended_working_set_size": 52 * 1024**3,
    })
    assert pro.recommended_mtp_depth == 1
    assert pro.recommended_prefix_slots == 2
    assert 40.0 < pro.jetsam_soft_limit_gb < 52.0

    mx_chip = detect_hardware_profile({
        "device_name": "Apple M4 Max",
        "memory_size": 128 * 1024**3,
        "max_recommended_working_set_size": 100 * 1024**3,
    })
    assert mx_chip.recommended_mtp_depth == 2
    assert mx_chip.recommended_prefix_slots == 4

    ultra = detect_hardware_profile({
        "device_name": "Apple M3 Ultra",
        "memory_size": 256 * 1024**3,
        "max_recommended_working_set_size": 200 * 1024**3,
    })
    assert ultra.recommended_mtp_depth == 3
    assert ultra.recommended_prefix_slots == 4


def test_quantized_8bit_dsa_kv_cache_dense_sparse_and_prefix_snapshot():
    mx.random.seed(77)
    # Use small index_topk=4 so both dense (T<=4) and sparse (T>4) paths execute!
    args = _mini_args(index_topk=4)
    model = Model(args)
    mx.eval(model.parameters())

    prefix = [1, 5, 9, 13, 17, 21]  # len=6 > topk=4 -> exercises sparse 8-bit gather!
    suffix = [25, 29]

    # Reference BF16 KV cache
    c_bf16 = model.make_cache(kv_bits=None)
    ic_bf16 = model.make_indexer_caches()
    out_bf16 = model(mx.array([prefix + suffix], dtype=mx.int32), cache=c_bf16, indexer_caches=ic_bf16)
    mx.eval(out_bf16)

    # 8-bit QuantizedKVCache with prefix snapshot + restore
    c_q8 = model.make_cache(kv_bits=8, kv_group_size=32)
    ic_q8 = model.make_indexer_caches()
    model(mx.array([prefix], dtype=mx.int32), cache=c_q8, indexer_caches=ic_q8)

    pcache = HybridPrefixCache(max_entries=2)
    pcache.put(snapshot_hybrid_state(prefix, model.model.layer_specs, c_q8, ic_q8))
    hit = pcache.match(prefix + suffix)
    assert hit is not None
    c_rest, ic_rest, _, _, _ = restore_hybrid_state(hit, model.model.layer_specs)

    out_q8 = model(mx.array([suffix], dtype=mx.int32), cache=c_rest, indexer_caches=ic_rest)
    mx.eval(out_q8)

    max_diff = mx.max(mx.abs(out_bf16[:, -1, :] - out_q8[:, -1, :])).item()
    assert max_diff < 0.15, f"8-bit DSA KV cache diverged too far: {max_diff}"
    assert not mx.any(mx.isnan(out_q8)).item()


def test_openai_responses_sync_and_stream():
    eng = FakeEngine()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(eng, api_key="secret"))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Non-streaming /v1/responses
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/responses",
            data=json.dumps({
                "model": "nemochonk-95b",
                "instructions": "Be concise.",
                "input": "Hello",
                "max_output_tokens": 512,
            }).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret",
            },
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode())
            assert data["object"] == "response"
            assert data["status"] == "completed"
            assert data["output_text"] == "Hello world!"
            assert data["usage"]["input_tokens"] == 12
            assert data["usage"]["output_tokens"] == 6

        # 2. Streaming SSE /v1/responses
        req_s = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/responses",
            data=json.dumps({
                "model": "nemochonk-95b",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}],
                "stream": True,
            }).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret",
            },
            method="POST",
        )
        with urllib.request.urlopen(req_s) as resp:
            body = resp.read().decode()
            assert "event: response.created" in body
            assert "event: response.output_text.delta" in body
            assert "event: response.completed" in body
    finally:
        server.shutdown()
        server.server_close()
