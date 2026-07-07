"""Pydantic v2 request/response models for the public API."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CouncilRequest(BaseModel):
    """Body of POST /council."""

    model_config = ConfigDict(protected_namespaces=())

    prompt: str = Field(..., min_length=1, description="The user question put to the council.")
    system: str | None = Field(
        default=None, description="Optional shared system prompt for all council members."
    )
    council_models: list[str] | None = Field(
        default=None,
        min_length=1,
        description="Model aliases answering in parallel. Defaults to COUNCIL_MODELS.",
    )
    critic_model: str | None = Field(
        default=None, description="Model alias that critiques the answers. Defaults to CRITIC_MODEL."
    )
    synthesizer_model: str | None = Field(
        default=None,
        description="Model alias that writes the final answer. Defaults to SYNTHESIZER_MODEL.",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class CouncilMember(BaseModel):
    """One council member's contribution (or failure)."""

    model_config = ConfigDict(protected_namespaces=())

    label: str = Field(..., description='Position label ("A", "B", ...).')
    model: str = Field(..., description="Model alias that produced this answer.")
    answer: str | None = Field(default=None, description="The answer, or null if the call failed.")
    error: str | None = Field(default=None, description="Error message if the model call failed.")
    latency_ms: int | None = Field(default=None, description="Wall-clock latency of the call.")


class Usage(BaseModel):
    """Aggregate token usage and cost across every LLM call in the pipeline."""

    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class CouncilResponse(BaseModel):
    """Body of the POST /council response — the full audit trail."""

    final_answer: str
    ranking: list[str] = Field(..., description="Labels best-to-worst per the critic.")
    council: list[CouncilMember]
    critique: dict[str, Any] | None = Field(
        default=None, description="Parsed critic JSON, or null if critique failed."
    )
    trace_url: str | None = Field(default=None, description="Langfuse trace URL, if tracing is on.")
    usage: Usage


class HealthResponse(BaseModel):
    """Body of GET /health."""

    status: str = "ok"
    litellm_reachable: bool
