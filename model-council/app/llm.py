"""Thin async client for the LiteLLM gateway.

All LLM traffic in the service goes through :func:`acomplete`, which POSTs to
the gateway's OpenAI-compatible ``/chat/completions`` endpoint. One shared
``httpx.AsyncClient`` is created on app startup and closed on shutdown.
"""

import logging
import time
from typing import Any

import httpx

from app.config import get_settings

logger = logging.getLogger("model_council.llm")

_client: httpx.AsyncClient | None = None


class LLMError(Exception):
    """Raised when the gateway returns a non-200 or an unusable payload."""

    def __init__(self, message: str, *, model: str | None = None, status_code: int | None = None):
        super().__init__(message)
        self.model = model
        self.status_code = status_code


async def startup() -> None:
    """Create the shared HTTP client. Called from the FastAPI lifespan."""
    global _client
    settings = get_settings()
    _client = httpx.AsyncClient(
        base_url=settings.litellm_base_url,
        timeout=httpx.Timeout(settings.request_timeout_seconds),
        headers={"Authorization": f"Bearer {settings.litellm_api_key}"},
    )


async def shutdown() -> None:
    """Close the shared HTTP client. Called from the FastAPI lifespan."""
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def _get_client() -> httpx.AsyncClient:
    """Return the shared client, lazily creating one outside the app lifecycle."""
    if _client is None:
        # Fallback for ad-hoc usage (scripts, REPL). Under FastAPI the client
        # is always created by the lifespan hook.
        import asyncio  # noqa: F401  (documents that this path is sync-safe)

        settings = get_settings()
        globals()["_client"] = httpx.AsyncClient(
            base_url=settings.litellm_base_url,
            timeout=httpx.Timeout(settings.request_timeout_seconds),
            headers={"Authorization": f"Bearer {settings.litellm_api_key}"},
        )
    assert _client is not None
    return _client


async def acomplete(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int | None = None,
) -> tuple[str, dict[str, Any], int]:
    """Run one chat completion through the LiteLLM gateway.

    Args:
        model: A model *alias* defined in litellm-config.yaml (e.g. "claude").
        messages: OpenAI-style message dicts.
        temperature: Sampling temperature.
        max_tokens: Optional completion-token cap.

    Returns:
        ``(content, usage, latency_ms)`` where ``usage`` is the gateway's usage
        dict, augmented with ``estimated_cost_usd`` when LiteLLM reports a
        per-response cost header.

    Raises:
        LLMError: On non-200 responses, transport failures, or empty payloads.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    started = time.perf_counter()
    try:
        response = await _get_client().post("/chat/completions", json=payload)
    except httpx.HTTPError as exc:
        raise LLMError(f"transport error calling model '{model}': {exc}", model=model) from exc
    latency_ms = int((time.perf_counter() - started) * 1000)

    if response.status_code != 200:
        raise LLMError(
            f"model '{model}' returned HTTP {response.status_code}: {response.text[:500]}",
            model=model,
            status_code=response.status_code,
        )

    try:
        body = response.json()
        content = body["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"model '{model}' returned an unparseable payload: {exc}", model=model) from exc
    if content is None:
        raise LLMError(f"model '{model}' returned empty content", model=model)

    usage: dict[str, Any] = body.get("usage") or {}
    cost_header = response.headers.get("x-litellm-response-cost")
    if cost_header:
        try:
            usage["estimated_cost_usd"] = float(cost_header)
        except ValueError:
            pass

    logger.info(
        "llm call finished",
        extra={"model": model, "latency_ms": latency_ms, "tokens": usage.get("total_tokens")},
    )
    return content, usage, latency_ms


async def check_gateway() -> bool:
    """Return True if the LiteLLM gateway answers its liveliness probe."""
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=5.0) as probe:
            response = await probe.get(f"{settings.litellm_base_url}/health/liveliness")
        return response.status_code == 200
    except httpx.HTTPError:
        return False
