"""Offline tests for the OpenAI-compatible/Ollama client, limits, metadata and cache."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from gee import run as run_module
from gee.llm_client import (
    CachingLLMClient,
    HttpTransport,
    LLMCallTimeout,
    LLMConfig,
    LLMConfigError,
    LLMRequestError,
    LLMResponseFormatError,
    LLMTimeCapExceeded,
    LLMUnreachableError,
    OpenAICompatibleClient,
    ResponseCache,
    TransportHTTPError,
    TransportProtocolError,
    TransportTimeout,
    TransportUnreachable,
    cache_key,
    client_from_env,
    collect_model_metadata,
    config_from_env,
    parse_ollama_show_output,
)

ENV = {
    "GEE_LLM_BASE_URL": "http://localhost:11434/v1",
    "GEE_LLM_API_KEY": "dummy-key",
    "GEE_LLM_MODEL": "test-model:3b",
    "GEE_LLM_TIMEOUT": "30",
    "GEE_LLM_TOTAL_TIME": "120",
}

METADATA = {
    "digest": "abc123def456",
    "size_bytes": 123456789,
    "parameter_size": "3B",
    "quantization_level": "Q4_K_M",
    "architecture": "qwen2",
    "context_length": 32768,
    "embedding_length": 2048,
    "ollama_show_available": True,
    "ollama_tags_available": True,
}


class StubTransport:
    """Records requests and returns queued responses or raises a fixed error."""

    def __init__(self, responses=None, error=None):
        self.calls: list[dict] = []
        self.responses = list(responses or [])
        self.error = error

    def post_json(self, url, headers, payload, timeout):
        self.calls.append(
            {"url": url, "headers": dict(headers), "payload": dict(payload), "timeout": timeout}
        )
        if self.error is not None:
            raise self.error
        if self.responses:
            return self.responses.pop(0)
        return {"choices": [{"message": {"content": "{}"}}]}


class FakeClock:
    def __init__(self, value: float = 0.0):
        self.value = value

    def __call__(self) -> float:
        return self.value


def make_client(transport=None, *, clock=None, metadata=METADATA, **config_kwargs):
    params = {
        "base_url": "http://localhost:11434/v1",
        "api_key": "dummy-key",
        "model": "test-model:3b",
        "timeout": 30.0,
        "total_time_cap": 120.0,
    }
    params.update(config_kwargs)
    return OpenAICompatibleClient(
        LLMConfig(**params),
        transport=transport or StubTransport(),
        metadata=metadata,
        clock=clock,
    )


# ---------------------------------------------------------------------------
# Configuration from the environment
# ---------------------------------------------------------------------------


def test_config_from_env_reads_required_and_optional_values():
    config = config_from_env(ENV)
    assert config.base_url == "http://localhost:11434/v1"
    assert config.api_key == "dummy-key"
    assert config.model == "test-model:3b"
    assert config.timeout == 30.0
    assert config.total_time_cap == 120.0
    assert config.temperature == 0.0
    assert config.seed == 42
    assert "dummy-key" not in repr(config)


def test_config_defaults_and_trailing_slash_stripping():
    config = config_from_env(
        {
            "GEE_LLM_BASE_URL": "http://localhost:11434/v1/",
            "GEE_LLM_API_KEY": "x",
            "GEE_LLM_MODEL": "m",
        }
    )
    assert config.base_url == "http://localhost:11434/v1"
    assert config.timeout == 120.0
    assert config.total_time_cap == 3600.0


@pytest.mark.parametrize("missing", ["GEE_LLM_BASE_URL", "GEE_LLM_API_KEY", "GEE_LLM_MODEL"])
def test_config_requires_each_variable_with_a_clear_no_fallback_message(missing):
    env = {k: v for k, v in ENV.items() if k != missing}
    with pytest.raises(LLMConfigError) as excinfo:
        config_from_env(env)
    message = str(excinfo.value)
    assert missing in message
    assert "never used as an automatic fallback" in message
    assert "--llm fake" in message


def test_config_rejects_blank_values():
    env = dict(ENV, GEE_LLM_MODEL="   ")
    with pytest.raises(LLMConfigError, match="GEE_LLM_MODEL"):
        config_from_env(env)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GEE_LLM_BASE_URL", "localhost:11434"),
        ("GEE_LLM_BASE_URL", "ftp://localhost/v1"),
        ("GEE_LLM_TIMEOUT", "abc"),
        ("GEE_LLM_TIMEOUT", "0"),
        ("GEE_LLM_TIMEOUT", "-5"),
        ("GEE_LLM_TIMEOUT", "nan"),
        ("GEE_LLM_TOTAL_TIME", "inf"),
        ("GEE_LLM_TOTAL_TIME", "-1"),
    ],
)
def test_config_rejects_invalid_values(name, value):
    env = dict(ENV)
    env[name] = value
    with pytest.raises(LLMConfigError) as excinfo:
        config_from_env(env)
    assert name in str(excinfo.value)


# ---------------------------------------------------------------------------
# Request shape and response parsing
# ---------------------------------------------------------------------------


def test_complete_sends_openai_compatible_json_request_with_temperature_zero_and_seed():
    transport = StubTransport(
        [{"choices": [{"message": {"role": "assistant", "content": '{"value": null}'}}]}]
    )
    client = make_client(transport)
    reply = client.complete("Please extract this report.")
    assert reply == '{"value": null}'
    assert client.requests_sent == 1
    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["url"] == "http://localhost:11434/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer dummy-key"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["timeout"] == 30.0
    payload = call["payload"]
    assert payload["model"] == "test-model:3b"
    assert payload["messages"] == [{"role": "user", "content": "Please extract this report."}]
    assert payload["temperature"] == 0.0
    assert payload["seed"] == 42
    assert payload["stream"] is False
    assert payload["response_format"] == {"type": "json_object"}


def test_model_info_contains_provenance_and_never_the_api_key():
    client = make_client()
    info = client.model_info()
    assert info["name"] == "test-model:3b"
    assert info["kind"] == "real_model"
    assert info["endpoint"] == "http://localhost:11434/v1"
    assert info["temperature"] == 0.0
    assert info["seed"] == 42
    assert info["response_format"] == "json_object"
    assert info["timeout_seconds"] == 30.0
    assert info["total_time_cap_seconds"] == 120.0
    assert info["digest"] == "abc123def456"
    assert info["size_bytes"] == 123456789
    assert info["parameter_size"] == "3B"
    assert info["quantization_level"] == "Q4_K_M"
    assert info["ollama_show_available"] is True
    assert "dummy-key" not in json.dumps(info)


def test_metadata_none_triggers_collection_without_network(monkeypatch):
    calls = {}

    def fake_collect(model, base_url, *, show_runner=None, tags_fetcher=None):
        calls["args"] = (model, base_url)
        return dict(METADATA)

    monkeypatch.setattr("gee.llm_client.collect_model_metadata", fake_collect)
    config = LLMConfig(base_url="http://localhost:11434/v1", api_key="k", model="m:1b")
    client = OpenAICompatibleClient(config, transport=StubTransport(), metadata=None)
    assert calls["args"] == ("m:1b", "http://localhost:11434/v1")
    assert client.model_info()["digest"] == "abc123def456"


# ---------------------------------------------------------------------------
# Failure modes (never fall back to FakeLLM)
# ---------------------------------------------------------------------------


def test_unreachable_server_raises_clear_error_without_fallback():
    transport = StubTransport(error=TransportUnreachable("connection refused"))
    client = make_client(transport)
    with pytest.raises(LLMUnreachableError) as excinfo:
        client.complete("prompt")
    message = str(excinfo.value)
    assert "Could not reach the LLM server at http://localhost:11434/v1" in message
    assert "connection refused" in message
    assert "ollama serve" in message
    assert "never used as an automatic fallback" in message
    assert client.requests_sent == 0


def test_per_call_timeout_raises_distinct_error():
    transport = StubTransport(error=TransportTimeout("timed out"))
    client = make_client(transport, clock=FakeClock(0.0), timeout=30.0, total_time_cap=120.0)
    with pytest.raises(LLMCallTimeout) as excinfo:
        client.complete("prompt")
    message = str(excinfo.value)
    assert "timed out after 30.0s" in message
    assert "GEE_LLM_TIMEOUT" in message
    assert "test-model:3b" in message


def test_http_error_is_reported_with_status_and_model_hint():
    transport = StubTransport(error=TransportHTTPError(404, '{"error":"model not found"}'))
    client = make_client(transport)
    with pytest.raises(LLMRequestError) as excinfo:
        client.complete("prompt")
    message = str(excinfo.value)
    assert "HTTP 404" in message
    assert "model not found" in message
    assert "ollama list" in message


def test_protocol_error_is_reported():
    transport = StubTransport(error=TransportProtocolError("response was not valid JSON"))
    client = make_client(transport)
    with pytest.raises(LLMResponseFormatError, match="unexpected response"):
        client.complete("prompt")


@pytest.mark.parametrize(
    "bad_response",
    [
        None,
        [],
        "text",
        {},
        {"choices": []},
        {"choices": "nope"},
        {"choices": [{}]},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": 123}}]},
        {"choices": [{"message": {"content": None}}]},
    ],
)
def test_unexpected_response_shapes_are_rejected(bad_response):
    transport = StubTransport([bad_response])
    client = make_client(transport)
    with pytest.raises(LLMResponseFormatError):
        client.complete("prompt")


def test_error_field_in_response_body_is_surfaced():
    transport = StubTransport([{"error": {"message": "model requires a newer version"}}])
    client = make_client(transport)
    with pytest.raises(LLMResponseFormatError, match="model requires a newer version"):
        client.complete("prompt")


# ---------------------------------------------------------------------------
# Per-call timeout and total time cap
# ---------------------------------------------------------------------------


class AdvancingTransport:
    def __init__(self, clock: FakeClock, advance: float, error=None):
        self.clock = clock
        self.advance = advance
        self.error = error
        self.calls = 0
        self.timeouts: list[float] = []

    def post_json(self, url, headers, payload, timeout):
        self.calls += 1
        self.timeouts.append(timeout)
        self.clock.value += self.advance
        if self.error is not None:
            raise self.error
        return {"choices": [{"message": {"content": "{}"}}]}


def test_next_call_after_total_time_cap_fails_before_contacting_the_server():
    clock = FakeClock(0.0)
    transport = AdvancingTransport(clock, advance=11.0)
    client = make_client(transport, clock=clock, timeout=100.0, total_time_cap=10.0)
    assert client.complete("first") == "{}"
    assert transport.calls == 1
    assert transport.timeouts == [10.0]  # min(per-call timeout, remaining cap)
    with pytest.raises(LLMTimeCapExceeded) as excinfo:
        client.complete("second")
    message = str(excinfo.value)
    assert "Total LLM time cap of 10.0s exceeded" in message
    assert "GEE_LLM_TOTAL_TIME" in message
    assert transport.calls == 1  # server was not contacted again


def test_timeout_hitting_the_total_cap_is_reported_as_cap_exceeded():
    clock = FakeClock(0.0)
    transport = AdvancingTransport(clock, advance=20.0, error=TransportTimeout("timed out"))
    client = make_client(transport, clock=clock, timeout=100.0, total_time_cap=10.0)
    with pytest.raises(LLMTimeCapExceeded):
        client.complete("prompt")
    assert transport.calls == 1
    assert transport.timeouts == [10.0]


def test_timeout_when_remaining_cap_is_shorter_than_per_call_timeout_is_cap_exceeded():
    clock = FakeClock(0.0)
    transport = AdvancingTransport(clock, advance=0.0, error=TransportTimeout("timed out"))
    client = make_client(transport, clock=clock, timeout=100.0, total_time_cap=10.0)
    with pytest.raises(LLMTimeCapExceeded):
        client.complete("prompt")
    assert transport.timeouts == [10.0]


def test_total_time_cap_set_at_construction_is_measured_from_first_call_window():
    clock = FakeClock(100.0)
    transport = AdvancingTransport(clock, advance=0.0)
    client = make_client(transport, clock=clock, timeout=5.0, total_time_cap=10.0)
    clock.value = 111.0  # clock moved past the cap before any request was made
    with pytest.raises(LLMTimeCapExceeded):
        client.complete("prompt")
    assert transport.calls == 0


# ---------------------------------------------------------------------------
# Ollama metadata
# ---------------------------------------------------------------------------

SHOW_OUTPUT = """  Model
    architecture        qwen2          
    parameters          3.1B           
    context length      32768          
    embedding length    2048           
    quantization        Q4_K_M         
    template source     go_template    

  Capabilities
    completion    
"""


def test_parse_ollama_show_output():
    parsed = parse_ollama_show_output(SHOW_OUTPUT)
    assert parsed == {
        "architecture": "qwen2",
        "parameter_size": "3.1B",
        "context_length": 32768,
        "embedding_length": 2048,
        "quantization_level": "Q4_K_M",
    }


def test_collect_model_metadata_merges_show_properties_and_tags_digest_size():
    def fake_runner(args, **kwargs):
        assert args == ["ollama", "show", "test-model:3b"]
        return subprocess.CompletedProcess(args=args, returncode=0, stdout=SHOW_OUTPUT, stderr="")

    def fake_tags(base_url, model):
        assert base_url == "http://localhost:11434/v1"
        assert model == "test-model:3b"
        return {
            "name": "test-model:3b",
            "digest": "deadbeef",
            "size": 4920753328,
            "details": {"parameter_size": "8.0B", "quantization_level": "Q4_K_M", "context_length": 131072},
        }

    metadata = collect_model_metadata(
        "test-model:3b", "http://localhost:11434/v1", show_runner=fake_runner, tags_fetcher=fake_tags
    )
    assert metadata["digest"] == "deadbeef"
    assert metadata["size_bytes"] == 4920753328
    # `ollama show` values win over /api/tags details when both exist
    assert metadata["parameter_size"] == "3.1B"
    assert metadata["quantization_level"] == "Q4_K_M"
    assert metadata["context_length"] == 32768
    assert metadata["embedding_length"] == 2048
    assert metadata["architecture"] == "qwen2"
    assert metadata["ollama_show_available"] is True
    assert metadata["ollama_tags_available"] is True


def test_collect_model_metadata_never_raises_when_tools_are_unavailable():
    def missing_runner(args, **kwargs):
        raise FileNotFoundError("ollama not on PATH")

    def missing_tags(base_url, model):
        raise OSError("connection refused")

    metadata = collect_model_metadata(
        "m", "http://localhost:11434/v1", show_runner=missing_runner, tags_fetcher=missing_tags
    )
    assert metadata["digest"] is None
    assert metadata["size_bytes"] is None
    assert metadata["ollama_show_available"] is False
    assert metadata["ollama_tags_available"] is False


def test_collect_model_metadata_handles_failed_show_command_and_missing_tags():
    def failing_runner(args, **kwargs):
        return subprocess.CompletedProcess(args=args, returncode=1, stdout="", stderr="not found")

    metadata = collect_model_metadata(
        "m", "http://localhost:11434/v1", show_runner=failing_runner, tags_fetcher=lambda b, m: None
    )
    assert metadata["ollama_show_available"] is False
    assert metadata["ollama_tags_available"] is False
    assert metadata["digest"] is None


# ---------------------------------------------------------------------------
# Response cache
# ---------------------------------------------------------------------------


def test_cache_key_is_sha256_of_model_and_prompt():
    key = cache_key("model-a", "prompt one")
    assert len(key) == 64 and all(ch in "0123456789abcdef" for ch in key)
    assert key == cache_key("model-a", "prompt one")
    assert key != cache_key("model-a", "prompt two")
    assert key != cache_key("model-b", "prompt one")


def test_response_cache_round_trip_corrupt_lines_and_first_wins(tmp_path):
    path = tmp_path / "nested" / "llm_cache.jsonl"
    cache = ResponseCache(path)
    assert len(cache) == 0 and not path.exists()
    cache.put("k1", "m", "reply1")
    cache.put("k2", "m", "reply2")
    cache.put("k1", "m", "ignored duplicate")
    assert cache.get("k1") == "reply1"
    assert cache.get("missing") is None
    assert path.read_text(encoding="utf-8").count("\n") == 2

    # Corrupt lines are skipped when reloading; valid entries survive.
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("not json\n\n")
        handle.write(json.dumps({"key": "k3"}) + "\n")  # missing response -> ignored
        handle.write(json.dumps({"key": "k3", "model": "m", "response": "reply3"}) + "\n")
    reloaded = ResponseCache(path)
    assert len(reloaded) == 3
    assert reloaded.get("k1") == "reply1"
    assert reloaded.get("k3") == "reply3"


class InnerClient:
    def __init__(self, model="model-a", fail=False):
        self.model = model
        self.fail = fail
        self.calls = 0
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        if self.fail:
            raise AssertionError("inner client must not be called on a cache hit")
        self.calls += 1
        self.prompts.append(prompt)
        return f"reply:{self.model}:{prompt}"

    def model_info(self):
        return {"kind": "real_model", "name": self.model, "digest": "d1"}


def test_caching_client_hits_misses_and_persistence(tmp_path):
    cache_path = tmp_path / "llm_cache.jsonl"
    inner = InnerClient("model-a")
    client = CachingLLMClient(inner, cache_path)

    assert client.complete("p1") == "reply:model-a:p1"
    assert client.complete("p1") == "reply:model-a:p1"
    assert client.complete("p2") == "reply:model-a:p2"
    assert inner.calls == 2
    assert client.cache_stats == {
        "hits": 1,
        "misses": 2,
        "writes": 2,
        "entries_loaded": 0,
    }

    lines = cache_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first_record = json.loads(lines[0])
    assert set(first_record) == {"key", "model", "response"}
    assert first_record["key"] == cache_key("model-a", "p1")
    assert first_record["model"] == "model-a"
    assert first_record["response"] == "reply:model-a:p1"

    # A fresh client over the same cache is fully offline for cached prompts.
    offline_client = CachingLLMClient(InnerClient("model-a", fail=True), cache_path)
    assert offline_client.cache_stats["entries_loaded"] == 2
    assert offline_client.complete("p1") == "reply:model-a:p1"
    assert offline_client.complete("p1") == "reply:model-a:p1"
    assert offline_client.complete("p2") == "reply:model-a:p2"
    assert offline_client.cache_stats["hits"] == 3
    assert offline_client.cache_stats["misses"] == 0
    assert offline_client.cache_stats["writes"] == 0
    info = offline_client.model_info()
    assert info["name"] == "model-a"
    assert info["digest"] == "d1"
    assert info["cache_path"] == str(cache_path)


def test_cache_key_includes_model_so_same_prompt_for_other_model_is_a_miss(tmp_path):
    cache_path = tmp_path / "llm_cache.jsonl"
    first = CachingLLMClient(InnerClient("model-a"), cache_path)
    first.complete("same prompt")
    second = CachingLLMClient(InnerClient("model-b"), cache_path)
    assert second.complete("same prompt") == "reply:model-b:same prompt"
    assert second.cache_stats == {"hits": 0, "misses": 1, "writes": 1, "entries_loaded": 1}


def test_failed_model_call_is_not_cached_and_can_be_retried(tmp_path):
    cache_path = tmp_path / "llm_cache.jsonl"

    class FailingInner:
        model = "model-a"

        def complete(self, prompt):
            raise LLMUnreachableError("server down")

    failing = CachingLLMClient(FailingInner(), cache_path)
    with pytest.raises(LLMUnreachableError):
        failing.complete("p1")
    assert failing.cache_stats == {"hits": 0, "misses": 1, "writes": 0, "entries_loaded": 0}
    assert not cache_path.exists()

    retry = CachingLLMClient(InnerClient("model-a"), cache_path)
    assert retry.complete("p1") == "reply:model-a:p1"
    assert retry.cache_stats["writes"] == 1


def test_cache_ignores_empty_or_malformed_cache_file(tmp_path):
    cache_path = tmp_path / "llm_cache.jsonl"
    cache_path.write_text("\n" + "garbage\n" + json.dumps({"key": "x"}) + "\n", encoding="utf-8")
    client = CachingLLMClient(InnerClient("model-a"), cache_path)
    assert client.cache_stats["entries_loaded"] == 0
    assert client.complete("p1") == "reply:model-a:p1"
    assert client.cache_stats["misses"] == 1


# ---------------------------------------------------------------------------
# client_from_env and runner wiring
# ---------------------------------------------------------------------------


def test_client_from_env_uses_given_cache_path_and_transport(tmp_path):
    cache_path = tmp_path / "results" / "llm_cache.jsonl"
    transport = StubTransport(
        [
            {"choices": [{"message": {"content": "cached-reply"}}]},
        ]
    )
    client = client_from_env(ENV, cache_path=cache_path, transport=transport, metadata=METADATA)
    assert client.complete("hello") == "cached-reply"
    assert client.complete("hello") == "cached-reply"
    assert len(transport.calls) == 1
    assert client.cache_stats == {"hits": 1, "misses": 1, "writes": 1, "entries_loaded": 0}
    assert cache_path.is_file()

    offline = client_from_env(
        ENV, cache_path=cache_path, transport=StubTransport(error=AssertionError("offline")), metadata=METADATA
    )
    assert offline.complete("hello") == "cached-reply"
    assert offline.cache_stats["entries_loaded"] == 1
    assert offline.model_info()["cache_path"] == str(cache_path)


def test_client_from_env_default_cache_path_is_results_llm_cache_jsonl():
    client = client_from_env(ENV, transport=StubTransport(), metadata=METADATA)
    assert client.cache_path == Path("results") / "llm_cache.jsonl"


def test_client_from_env_raises_on_missing_config():
    with pytest.raises(LLMConfigError):
        client_from_env({}, cache_path="unused.jsonl")


def test_http_transport_unreachable_is_wrapped(monkeypatch):
    import urllib.error

    def fake_urlopen(*args, **kwargs):
        raise urllib.error.URLError(ConnectionRefusedError("connection refused"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    transport = HttpTransport()
    with pytest.raises(TransportUnreachable):
        transport.post_json("http://localhost:1/v1/chat/completions", {}, {"x": 1}, 1.0)


def test_http_transport_timeout_is_wrapped(monkeypatch):
    def fake_urlopen(*args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(TransportTimeout):
        HttpTransport().post_json("http://localhost:1/v1/chat/completions", {}, {"x": 1}, 1.0)


def test_runner_real_mode_without_env_fails_clearly_and_writes_nothing(tmp_path, monkeypatch, capsys):
    for name in list(__import__("os").environ):
        if name.startswith("GEE_"):
            monkeypatch.delenv(name, raising=False)
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    code = run_module.main(
        [
            "--llm", "real",
            "--n", "4",
            "--dataset-size", "8",
            "--bootstrap-resamples", "5",
            "--data-dir", str(data_dir),
            "--results-dir", str(results_dir),
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err
    assert "GEE_LLM_BASE_URL" in captured.err
    assert "--llm fake" in captured.err
    assert not data_dir.exists()
    assert not results_dir.exists()


def test_runner_real_mode_unreachable_fails_without_fallback(tmp_path, monkeypatch, capsys):
    class UnreachableClient:
        model = "unreachable-model"

        def __init__(self, cache_path):
            from gee.llm_client import CachingLLMClient as _Cache

            self._real = _Cache(self, cache_path)

        def complete(self, prompt):
            raise LLMUnreachableError(
                "Could not reach the LLM server at http://localhost:11434/v1 (connection refused). "
                "The scripted FakeLLM is never used as an automatic fallback."
            )

    import gee.llm_client as llm_client_module

    def fake_client_from_env(cache_path=None, **kwargs):
        return UnreachableClient(cache_path)

    monkeypatch.setattr(llm_client_module, "client_from_env", fake_client_from_env)
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    code = run_module.main(
        [
            "--llm", "real",
            "--n", "4",
            "--dataset-size", "8",
            "--bootstrap-resamples", "5",
            "--data-dir", str(data_dir),
            "--results-dir", str(results_dir),
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "Could not reach the LLM server" in captured.err
    assert not (results_dir / "results.json").exists()
    assert not (results_dir / "REPORT.md").exists()


class StubModelClient:
    """Stands in for a real model behind the cache; returns all-null JSON."""

    model = "stub-model:1b"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        return json.dumps({name: None for name in (
            "test_name", "value", "unit", "reference_range",
            "abnormal_flag", "collection_date", "lab_name",
        )})

    def model_info(self):
        return {
            "kind": "real_model",
            "name": self.model,
            "serving_stack": "Ollama, OpenAI-compatible endpoint",
            "endpoint": "http://stub.local/v1",
            "temperature": 0.0,
            "seed": 42,
            "response_format": "json_object",
            "digest": "feedface0123456789",
            "size_bytes": 1073741824,
            "parameter_size": "1B",
            "quantization_level": "Q4_0",
            "ollama_show_available": True,
            "ollama_tags_available": True,
        }


def test_runner_real_mode_through_stub_model_caches_and_labels_report(tmp_path, monkeypatch):
    import gee.llm_client as llm_client_module

    inner = StubModelClient()

    def fake_client_from_env(cache_path=None, **kwargs):
        return CachingLLMClient(inner, cache_path)

    monkeypatch.setattr(llm_client_module, "client_from_env", fake_client_from_env)
    common = [
        "--llm", "real",
        "--n", "6",
        "--seed", "42",
        "--dataset-size", "12",
        "--bootstrap-resamples", "10",
        "--bootstrap-seed", "12345",
        "--data-dir", str(tmp_path / "data"),
        "--results-dir", str(tmp_path / "results"),
    ]
    assert run_module.run(common) == 0
    results_path = tmp_path / "results" / "results.json"
    report_path = tmp_path / "results" / "REPORT.md"
    cache_path = tmp_path / "results" / "llm_cache.jsonl"

    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["llm"]["mode"] == "real"
    assert results["llm"]["scripted_baseline"] is False
    assert results["llm"]["model"]["name"] == "stub-model:1b"
    assert results["llm"]["model"]["digest"] == "feedface0123456789"
    assert results["llm"]["model"]["size_bytes"] == 1073741824
    assert results["llm"]["calls"] == 6
    assert results["llm"]["parse_errors"] == 0
    assert results["llm"]["cache"] == {
        "hits": 0,
        "misses": 6,
        "writes": 6,
        "entries_loaded": 0,
    }
    assert results["systems"]["llm"]["kind"] == "real_llm"
    assert results["systems"]["llm"]["is_scripted_baseline"] is False
    assert results["systems"]["llm"]["display_name"] == "LLM extractor (stub-model:1b)"
    assert inner.calls == 6
    lines = cache_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6
    assert all(json.loads(line)["model"] == "stub-model:1b" for line in lines)

    report = report_path.read_text(encoding="utf-8")
    assert "Primary results." in report
    assert "real model served by Ollama" in report
    assert "stub-model:1b" in report
    assert "feedface0123456789" in report
    assert "1.00 GiB (1073741824 bytes)" in report
    assert "FakeLLM rows are a scripted baseline" not in report
    assert "scripted baseline, not a model result" not in report

    # Second run: everything comes from the cache; no extra model calls.
    assert run_module.run(common) == 0
    rerun = json.loads(results_path.read_text(encoding="utf-8"))
    assert inner.calls == 6
    assert rerun["llm"]["cache"] == {
        "hits": 6,
        "misses": 0,
        "writes": 0,
        "entries_loaded": 6,
    }
    rerun_report = report_path.read_text(encoding="utf-8")
    assert "hits=6, misses=0, writes=0, entries_loaded=6" in rerun_report
    # Everything except the recorded cache statistics is identical to the first report.
    def without_cache_line(text):
        return "\n".join(line for line in text.splitlines() if "LLM response cache" not in line)

    assert without_cache_line(rerun_report) == without_cache_line(report)
    first = json.loads(json.dumps(results))
    first.pop("generated_at")
    rerun.pop("generated_at")
    first["llm"].pop("cache")
    rerun["llm"].pop("cache")
    assert rerun == first
