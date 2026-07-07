"""Langfuse tracing with graceful no-op degradation.

If LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are absent (or the SDK errors at
init), every helper silently degrades to a no-op so tracing can never take
the service down. council.py only talks to the ``TraceHandle`` / ``SpanHandle``
wrappers defined here, never to the Langfuse SDK directly.
"""

import logging
from functools import lru_cache
from typing import Any

from app.config import get_settings

logger = logging.getLogger("model_council.tracing")


class SpanHandle:
    """A Langfuse span, or a no-op when tracing is disabled."""

    def __init__(self, span: Any | None):
        self._span = span

    def end(self, output: Any = None, level: str | None = None, status_message: str | None = None) -> None:
        """Close the span, attaching its output (and optional error level)."""
        if self._span is None:
            return
        try:
            kwargs: dict[str, Any] = {"output": output}
            if level:
                kwargs["level"] = level
            if status_message:
                kwargs["status_message"] = status_message
            self._span.end(**kwargs)
        except Exception:  # noqa: BLE001 — tracing must never break a request
            logger.warning("failed to end langfuse span", exc_info=True)


class TraceHandle:
    """A Langfuse trace, or a no-op when tracing is disabled."""

    def __init__(self, trace: Any | None):
        self._trace = trace

    def span(self, name: str, input: Any = None) -> SpanHandle:
        """Open a nested span under this trace."""
        if self._trace is None:
            return SpanHandle(None)
        try:
            return SpanHandle(self._trace.span(name=name, input=input))
        except Exception:  # noqa: BLE001
            logger.warning("failed to open langfuse span", exc_info=True)
            return SpanHandle(None)

    def end(self, output: Any = None) -> None:
        """Attach the final output to the trace."""
        if self._trace is None:
            return
        try:
            self._trace.update(output=output)
        except Exception:  # noqa: BLE001
            logger.warning("failed to update langfuse trace", exc_info=True)

    @property
    def url(self) -> str | None:
        """Public URL of this trace in the Langfuse UI, or None when disabled."""
        if self._trace is None:
            return None
        try:
            return self._trace.get_trace_url()
        except Exception:  # noqa: BLE001
            return None


class Tracer:
    """Factory for traces; holds the (optional) Langfuse client."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client: Any | None = None
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                logger.info("langfuse tracing enabled", extra={"host": settings.langfuse_host})
            except Exception:  # noqa: BLE001
                logger.warning("langfuse init failed; tracing disabled", exc_info=True)
        else:
            logger.info("langfuse keys absent; tracing disabled (no-op mode)")

    @property
    def enabled(self) -> bool:
        """Whether real tracing is active."""
        return self._client is not None

    def start_trace(self, name: str, input: Any = None, metadata: dict[str, Any] | None = None) -> TraceHandle:
        """Start a new top-level trace (no-op handle when disabled)."""
        if self._client is None:
            return TraceHandle(None)
        try:
            return TraceHandle(self._client.trace(name=name, input=input, metadata=metadata))
        except Exception:  # noqa: BLE001
            logger.warning("failed to start langfuse trace", exc_info=True)
            return TraceHandle(None)

    def flush(self) -> None:
        """Flush buffered events; called on app shutdown."""
        if self._client is not None:
            try:
                self._client.flush()
            except Exception:  # noqa: BLE001
                logger.warning("langfuse flush failed", exc_info=True)


@lru_cache
def get_tracer() -> Tracer:
    """Return the cached process-wide tracer."""
    return Tracer()
