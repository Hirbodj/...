"""FastAPI application: routes, lifespan, structured JSON logging."""

import json
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import AsyncIterator, Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request, Response

from app import llm
from app.config import get_settings
from app.council import CouncilError, run_council
from app.schemas import CouncilRequest, CouncilResponse, HealthResponse
from app.tracing import get_tracer

_request_id: ContextVar[str] = ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    """Render every log record as one JSON object per line."""

    _RESERVED = frozenset(
        logging.LogRecord("", 0, "", 0, "", (), None).__dict__
    ) | {"message", "asctime", "taskName"}

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": _request_id.get(),
        }
        for key, value in record.__dict__.items():  # extras passed via `extra=`
            if key not in self._RESERVED and not key.startswith("_"):
                entry[key] = value
        if record.exc_info:
            entry["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging() -> None:
    """Install the JSON formatter on the root logger (idempotent)."""
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.handlers = [handler]
    root.setLevel(logging.INFO)


configure_logging()
logger = logging.getLogger("model_council.api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create shared resources on startup; release them on shutdown."""
    await llm.startup()
    get_tracer()  # initialise (or no-op) Langfuse once, eagerly
    logger.info("model-council started", extra={"litellm": get_settings().litellm_base_url})
    try:
        yield
    finally:
        get_tracer().flush()
        await llm.shutdown()


app = FastAPI(
    title="Model Council",
    description="Multi-agent adversarial review: parallel answers, critique, synthesis.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Attach a per-request id to logs and echo it as X-Request-ID."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    token = _request_id.set(request_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        _request_id.reset(token)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request finished",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": int((time.perf_counter() - started) * 1000),
        },
    )
    return response


@app.post("/council", response_model=CouncilResponse)
async def council(request: CouncilRequest) -> CouncilResponse:
    """Run the fan-out → critique → synthesis pipeline and return the full trail."""
    try:
        return await run_council(request)
    except CouncilError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness for this service plus reachability of the LiteLLM gateway."""
    return HealthResponse(status="ok", litellm_reachable=await llm.check_gateway())
