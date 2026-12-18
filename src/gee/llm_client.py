"""OpenAI-compatible LLM client (for Ollama) with a disk response cache.

Configuration comes only from environment variables:

``GEE_LLM_BASE_URL``
    OpenAI-compatible base URL, e.g. ``http://localhost:11434/v1``.
``GEE_LLM_API_KEY``
    API key sent as a bearer token; with Ollama any non-empty dummy value works.
``GEE_LLM_MODEL``
    Model name as listed by ``ollama list`` (e.g. ``qwen2.5:3b``).
``GEE_LLM_TIMEOUT`` (optional)
    Per-request timeout in seconds (default 120).
``GEE_LLM_TOTAL_TIME`` (optional)
    Total wall-clock cap for all uncached model calls in a run, in seconds
    (default 3600).

Every reply is cached in a JSONL file (``results/llm_cache.jsonl`` for the
standard run) keyed by ``sha256`` of ``(model, prompt)``.  A cached reply is
returned without contacting the server, so reruns are offline and
reproducible.  If the server cannot be reached the client raises
:class:`LLMUnreachableError`; it never falls back to the scripted FakeLLM.

The HTTP layer is behind a tiny transport protocol so tests can run entirely
offline with a stub transport.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class LLMClientError(RuntimeError):
    """Base class for every real-model client error."""


class LLMConfigError(LLMClientError):
    """Missing or invalid configuration in the GEE_LLM_* environment variables."""


class LLMUnreachableError(LLMClientError):
    """The model server could not be reached."""


class LLMCallTimeout(LLMClientError):
    """A single model request exceeded the per-call timeout."""


class LLMTimeCapExceeded(LLMClientError):
    """The total time cap for uncached model calls was exceeded."""


class LLMRequestError(LLMClientError):
    """The server answered with an HTTP error or transport protocol failure."""


class LLMResponseFormatError(LLMClientError):
    """The server's JSON response did not have the chat-completion shape."""


# ---------------------------------------------------------------------------
# Transport layer
# ---------------------------------------------------------------------------


class TransportError(Exception):
    """Low-level transport failure (no HTTP response usable by the client)."""


class TransportUnreachable(TransportError):
    """Connection could not be established."""


class TransportTimeout(TransportError):
    """The request timed out."""


class TransportHTTPError(TransportError):
    """The server returned a non-2xx HTTP status."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class TransportProtocolError(TransportError):
    """The response body was not valid JSON."""


@runtime_checkable
class Transport(Protocol):
    def post_json(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float
    ) -> Any:  # pragma: no cover - protocol
        ...


class HttpTransport:
    """Real HTTP transport using only the standard library."""

    def post_json(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float
    ) -> Any:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()[:800]
            except Exception:  # pragma: no cover - best effort detail
                pass
            raise TransportHTTPError(exc.code, detail or str(exc.reason)) from exc
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise TransportTimeout(f"timed out after {timeout:g}s") from exc
            raise TransportUnreachable(str(reason)) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise TransportTimeout(f"timed out after {timeout:g}s") from exc
        except OSError as exc:
            raise TransportUnreachable(str(exc)) from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TransportProtocolError(f"response was not valid JSON: {exc}") from exc


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_TOTAL_TIME_CAP_SECONDS = 3600.0
DEFAULT_LLM_SEED = 42

_ENV_REQUIRED = ("GEE_LLM_BASE_URL", "GEE_LLM_API_KEY", "GEE_LLM_MODEL")


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    total_time_cap: float = DEFAULT_TOTAL_TIME_CAP_SECONDS
    temperature: float = 0.0
    seed: int = DEFAULT_LLM_SEED


def _positive_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        raise LLMConfigError(f"{name} must be a number of seconds, got {raw!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise LLMConfigError(f"{name} must be a positive number of seconds, got {raw!r}")
    return value


def config_from_env(env: Mapping[str, str] | None = None) -> LLMConfig:
    """Read and validate the real-LLM configuration from environment variables."""
    env = os.environ if env is None else env
    missing = [name for name in _ENV_REQUIRED if not (env.get(name) or "").strip()]
    if missing:
        raise LLMConfigError(
            "Missing required environment variable(s) for the real LLM run: "
            + ", ".join(missing)
            + ". Configure an Ollama/OpenAI-compatible server, for example "
            "GEE_LLM_BASE_URL=http://localhost:11434/v1, GEE_LLM_API_KEY=ollama, "
            "GEE_LLM_MODEL=<model from `ollama list`>. The scripted FakeLLM is never used "
            "as an automatic fallback; pass --llm fake to run the offline scripted baseline "
            "explicitly."
        )
    base_url = env["GEE_LLM_BASE_URL"].strip().rstrip("/")
    if not (base_url.startswith("http://") or base_url.startswith("https://")):
        raise LLMConfigError(
            f"GEE_LLM_BASE_URL must start with http:// or https://, got {base_url!r}"
        )
    return LLMConfig(
        base_url=base_url,
        api_key=env["GEE_LLM_API_KEY"].strip(),
        model=env["GEE_LLM_MODEL"].strip(),
        timeout=_positive_float(env, "GEE_LLM_TIMEOUT", DEFAULT_TIMEOUT_SECONDS),
        total_time_cap=_positive_float(env, "GEE_LLM_TOTAL_TIME", DEFAULT_TOTAL_TIME_CAP_SECONDS),
    )


# ---------------------------------------------------------------------------
# Optional Ollama metadata (`ollama show` + /api/tags)
# ---------------------------------------------------------------------------

_SHOW_FIELDS: dict[str, re.Pattern[str]] = {
    "architecture": re.compile(r"^\s*architecture\s{2,}(\S.*?)\s*$"),
    "parameter_size": re.compile(r"^\s*parameters\s{2,}(\S.*?)\s*$"),
    "context_length": re.compile(r"^\s*context length\s{2,}(\S.*?)\s*$"),
    "embedding_length": re.compile(r"^\s*embedding length\s{2,}(\S.*?)\s*$"),
    "quantization_level": re.compile(r"^\s*quantization\s{2,}(\S.*?)\s*$"),
}

_INT_FIELDS = {"context_length", "embedding_length"}


def parse_ollama_show_output(text: str) -> dict[str, Any]:
    """Parse the ``Model`` property lines printed by ``ollama show <model>``."""
    parsed: dict[str, Any] = {}
    for line in text.splitlines():
        for key, pattern in _SHOW_FIELDS.items():
            if key in parsed:
                continue
            match = pattern.match(line)
            if not match:
                continue
            value = match.group(1).strip()
            if key in _INT_FIELDS and value.isdigit():
                parsed[key] = int(value)
            else:
                parsed[key] = value
    return parsed


def _run_ollama_show(
    model: str, runner: Callable[..., Any] | None = None
) -> dict[str, Any] | None:
    runner = runner or subprocess.run
    try:
        completed = runner(
            ["ollama", "show", model],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(completed, "returncode", 1) != 0:
        return None
    parsed = parse_ollama_show_output(getattr(completed, "stdout", "") or "")
    return parsed or None


def _ollama_origin(base_url: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    origin = base_url.rstrip("/")
    if origin.endswith("/v1"):
        origin = origin[: -len("/v1")]
    return origin


def _fetch_ollama_tags_entry(
    base_url: str, model: str, timeout: float = 4.0
) -> dict[str, Any] | None:
    url = _ollama_origin(base_url) + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return None
    for entry in models:
        if isinstance(entry, dict) and (entry.get("name") == model or entry.get("model") == model):
            return entry
    return None


def collect_model_metadata(
    model: str,
    base_url: str,
    *,
    show_runner: Callable[..., Any] | None = None,
    tags_fetcher: Callable[..., dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Best-effort Ollama metadata: digest/size and model properties.

    Never raises: metadata is recorded when ``ollama show`` or the local
    Ollama ``/api/tags`` endpoint is reachable, and left as ``None`` otherwise
    (e.g. while rerunning offline from the response cache).
    """
    metadata: dict[str, Any] = {
        "digest": None,
        "size_bytes": None,
        "parameter_size": None,
        "quantization_level": None,
        "architecture": None,
        "context_length": None,
        "embedding_length": None,
        "ollama_show_available": False,
        "ollama_tags_available": False,
    }
    show = _run_ollama_show(model, runner=show_runner)
    if show:
        metadata["ollama_show_available"] = True
        for key, value in show.items():
            if key in metadata and value is not None:
                metadata[key] = value

    fetcher = tags_fetcher or _fetch_ollama_tags_entry
    try:
        entry = fetcher(base_url, model)
    except Exception:
        entry = None
    if isinstance(entry, dict):
        metadata["ollama_tags_available"] = True
        digest = entry.get("digest")
        size = entry.get("size")
        if isinstance(digest, str) and digest:
            metadata["digest"] = digest
        if isinstance(size, int) and size > 0:
            metadata["size_bytes"] = size
        details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
        if metadata["parameter_size"] is None and details.get("parameter_size"):
            metadata["parameter_size"] = details["parameter_size"]
        if metadata["quantization_level"] is None and details.get("quantization_level"):
            metadata["quantization_level"] = details["quantization_level"]
        if metadata["architecture"] is None and details.get("family"):
            metadata["architecture"] = details["family"]
        if metadata["context_length"] is None and isinstance(details.get("context_length"), int):
            metadata["context_length"] = details["context_length"]
    return metadata


# ---------------------------------------------------------------------------
# OpenAI-compatible client
# ---------------------------------------------------------------------------


class OpenAICompatibleClient:
    """Chat-completions client for Ollama's OpenAI-compatible endpoint."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        transport: Transport | None = None,
        metadata: dict[str, Any] | None = None,
        clock: Callable[[], float] | None = None,
        show_runner: Callable[..., Any] | None = None,
        tags_fetcher: Callable[..., dict[str, Any] | None] | None = None,
    ) -> None:
        self.config = config
        self.model = config.model
        self.base_url = config.base_url
        self.timeout = config.timeout
        self.total_time_cap = config.total_time_cap
        self.transport: Transport = transport or HttpTransport()
        self._clock = clock or time.monotonic
        self._started_at = self._clock()
        self.requests_sent = 0
        if metadata is None:
            metadata = collect_model_metadata(
                config.model,
                config.base_url,
                show_runner=show_runner,
                tags_fetcher=tags_fetcher,
            )
        self.metadata: dict[str, Any] = dict(metadata)

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def model_info(self) -> dict[str, Any]:
        """Provenance recorded in results.json (never includes the API key)."""
        return {
            "kind": "real_model",
            "name": self.model,
            "serving_stack": "Ollama, OpenAI-compatible endpoint",
            "endpoint": self.base_url,
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "response_format": "json_object",
            "timeout_seconds": self.timeout,
            "total_time_cap_seconds": self.total_time_cap,
            "digest": self.metadata.get("digest"),
            "size_bytes": self.metadata.get("size_bytes"),
            "parameter_size": self.metadata.get("parameter_size"),
            "quantization_level": self.metadata.get("quantization_level"),
            "architecture": self.metadata.get("architecture"),
            "context_length": self.metadata.get("context_length"),
            "embedding_length": self.metadata.get("embedding_length"),
            "ollama_show_available": bool(self.metadata.get("ollama_show_available")),
            "ollama_tags_available": bool(self.metadata.get("ollama_tags_available")),
        }

    def _time_cap_error(self, elapsed: float) -> LLMTimeCapExceeded:
        return LLMTimeCapExceeded(
            f"Total LLM time cap of {self.total_time_cap:.1f}s exceeded after {elapsed:.1f}s "
            f"(model {self.model!r} at {self.base_url}). Raise GEE_LLM_TOTAL_TIME or rerun to "
            "reuse cached responses; the scripted FakeLLM was not used."
        )

    def complete(self, prompt: str) -> str:
        elapsed = self._clock() - self._started_at
        remaining = self.total_time_cap - elapsed
        if remaining <= 0:
            raise self._time_cap_error(elapsed)
        request_timeout = min(self.timeout, remaining)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        try:
            data = self.transport.post_json(self.endpoint, headers, payload, request_timeout)
        except TransportTimeout as exc:
            elapsed_after = self._clock() - self._started_at
            if request_timeout < self.timeout or elapsed_after >= self.total_time_cap:
                raise self._time_cap_error(elapsed_after) from exc
            raise LLMCallTimeout(
                f"LLM request timed out after {request_timeout:.1f}s (model {self.model!r} at "
                f"{self.endpoint}). Raise GEE_LLM_TIMEOUT or GEE_LLM_TOTAL_TIME."
            ) from exc
        except TransportUnreachable as exc:
            raise LLMUnreachableError(
                f"Could not reach the LLM server at {self.base_url} ({exc}). Check that Ollama "
                "is running (`ollama serve`) and that GEE_LLM_BASE_URL and GEE_LLM_MODEL are "
                "correct. The scripted FakeLLM is never used as an automatic fallback."
            ) from exc
        except TransportHTTPError as exc:
            raise LLMRequestError(
                f"LLM server at {self.base_url} returned an error for model {self.model!r}: "
                f"{exc}. Check GEE_LLM_MODEL against `ollama list`."
            ) from exc
        except TransportProtocolError as exc:
            raise LLMResponseFormatError(
                f"LLM server at {self.base_url} returned an unexpected response: {exc}"
            ) from exc
        self.requests_sent += 1
        return self._extract_content(data)

    def _extract_content(self, data: Any) -> str:
        if not isinstance(data, dict):
            raise LLMResponseFormatError("LLM response JSON is not an object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            error = data.get("error")
            detail = ""
            if isinstance(error, dict):
                detail = str(error.get("message") or error)
            elif error is not None:
                detail = str(error)
            raise LLMResponseFormatError(
                "LLM response has no choices" + (f": {detail}" if detail else "")
            )
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LLMResponseFormatError("LLM response message has no text content")
        return content


# ---------------------------------------------------------------------------
# Response cache
# ---------------------------------------------------------------------------


def cache_key(model: str, prompt: str) -> str:
    """Stable SHA-256 key over exactly ``(model, prompt)``."""
    payload = json.dumps(
        {"model": model, "prompt": prompt},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """Append-only JSONL cache mapping key -> response text."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._entries: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8", newline="\n") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    isinstance(record, dict)
                    and isinstance(record.get("key"), str)
                    and isinstance(record.get("response"), str)
                ):
                    # Keep the first cached reply if a key ever appears twice.
                    self._entries.setdefault(record["key"], record["response"])

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def get(self, key: str) -> str | None:
        return self._entries.get(key)

    def put(self, key: str, model: str, response: str) -> None:
        if key in self._entries:
            return
        self._entries[key] = response
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"key": key, "model": model, "response": response}
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


class CachingLLMClient:
    """LLMClient wrapper that serves cached replies before calling the model."""

    def __init__(self, inner: Any, cache_path: str | Path) -> None:
        self.inner = inner
        self.model = inner.model
        self.cache_path = Path(cache_path)
        self.cache = ResponseCache(self.cache_path)
        self.cache_stats: dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "writes": 0,
            "entries_loaded": len(self.cache),
        }

    def complete(self, prompt: str) -> str:
        key = cache_key(self.model, prompt)
        cached = self.cache.get(key)
        if cached is not None:
            self.cache_stats["hits"] += 1
            return cached
        self.cache_stats["misses"] += 1
        response = self.inner.complete(prompt)
        self.cache.put(key, self.model, response)
        self.cache_stats["writes"] += 1
        return response

    def model_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {}
        method = getattr(self.inner, "model_info", None)
        if callable(method):
            info = dict(method())
        info["cache_path"] = str(self.cache_path)
        return info


def client_from_env(
    env: Mapping[str, str] | None = None,
    *,
    cache_path: str | Path | None = None,
    transport: Transport | None = None,
    metadata: dict[str, Any] | None = None,
    clock: Callable[[], float] | None = None,
    show_runner: Callable[..., Any] | None = None,
    tags_fetcher: Callable[..., dict[str, Any] | None] | None = None,
) -> CachingLLMClient:
    """Build the cached OpenAI-compatible client from environment variables."""
    config = config_from_env(env)
    inner = OpenAICompatibleClient(
        config,
        transport=transport,
        metadata=metadata,
        clock=clock,
        show_runner=show_runner,
        tags_fetcher=tags_fetcher,
    )
    path = Path(cache_path) if cache_path is not None else Path("results") / "llm_cache.jsonl"
    return CachingLLMClient(inner, path)
