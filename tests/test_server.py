"""Unit tests for the OpenAI + Anthropic/Claude Code API server & security controls."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from nemochonk_mlx.engine import SamplingParams, StreamEvent, parse_mistral_tool_calls
from nemochonk_mlx.server import make_handler


class FakeEngine:
    active_gb = 42.36
    peak_gb = 42.66

    def stream_chat(self, messages, params=None, tools=None, cancel=None):
        yield StreamEvent(kind="prefill", prompt_tokens=12, prefill_tps=180.0)
        yield StreamEvent(kind="thinking", text="Let me check. ")
        yield StreamEvent(kind="text", text="Hello ")
        yield StreamEvent(kind="text", text="world!")
        yield StreamEvent(
            kind="done",
            prompt_tokens=12,
            completion_tokens=6,
            decode_tps=52.0,
            finish_reason="stop",
        )


@pytest.fixture
def live_server():
    srv = ThreadingHTTPServer(
        ("127.0.0.1", 0), make_handler(FakeEngine(), model_id="nemochonk-95b", api_key="secret-test-key")
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()


def test_health_and_auth_enforcement(live_server):
    # /health is unauthenticated
    with urllib.request.urlopen(f"{live_server}/health") as r:
        assert r.status == 200
        assert json.loads(r.read())["status"] == "ok"

    # /v1/models without key -> 401
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(f"{live_server}/v1/models")
    assert exc.value.code == 401

    # /v1/models with valid Bearer -> 200
    req = urllib.request.Request(
        f"{live_server}/v1/models", headers={"Authorization": "Bearer secret-test-key"}
    )
    with urllib.request.urlopen(req) as r:
        data = json.loads(r.read())
        assert data["data"][0]["id"] == "nemochonk-95b"


def test_openai_chat_completions_sync_and_stream(live_server):
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer secret-test-key",
    }
    # Non-streaming
    req = urllib.request.Request(
        f"{live_server}/v1/chat/completions",
        data=json.dumps({"model": "nemochonk-95b", "messages": [{"role": "user", "content": "hi"}]}).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req) as r:
        body = json.loads(r.read())
        msg = body["choices"][0]["message"]
        assert msg["content"] == "Hello world!"
        assert msg["reasoning_content"] == "Let me check. "
        assert body["usage"]["total_tokens"] == 18

    # Streaming SSE
    req_s = urllib.request.Request(
        f"{live_server}/v1/chat/completions",
        data=json.dumps({"model": "nemochonk-95b", "messages": [{"role": "user", "content": "hi"}], "stream": True}).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req_s) as r:
        raw = r.read().decode()
        assert "data: [DONE]" in raw
        assert '"reasoning_content": "Let me check. "' in raw
        assert '"content": "world!"' in raw


def test_anthropic_messages_claude_code_compat(live_server):
    headers = {
        "Content-Type": "application/json",
        "x-api-key": "secret-test-key",
    }
    # Streaming Anthropic SSE (used by Claude Code)
    req = urllib.request.Request(
        f"{live_server}/v1/messages",
        data=json.dumps({
            "model": "nemochonk-95b",
            "system": "You are a helpful coding assistant.",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 256,
            "stream": True,
        }).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req) as r:
        raw = r.read().decode()
        assert "event: message_start" in raw
        assert "thinking_delta" in raw
        assert "text_delta" in raw
        assert "event: message_stop" in raw


def test_input_validation_and_tool_call_parser(live_server):
    headers = {"Content-Type": "application/json", "Authorization": "Bearer secret-test-key"}
    req = urllib.request.Request(
        f"{live_server}/v1/chat/completions",
        data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "temperature": 9.9}).encode(),
        headers=headers,
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req)
    assert exc.value.code == 400

    calls = parse_mistral_tool_calls('[{"name": "get_weather", "arguments": {"city": "Paris"}}]')
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}
