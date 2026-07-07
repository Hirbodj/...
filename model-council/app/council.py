"""Council orchestration: parallel fan-out → critique → synthesis.

The pipeline degrades gracefully: a failed council member is recorded but
never fails the request; unparseable critic output falls back to submission
order; a failed synthesizer falls back to the top-ranked raw answer. The
request only errors out if *every* council member fails.
"""

import asyncio
import json
import logging
import re
import string
from typing import Any

from app import llm
from app.config import get_settings
from app.rubric import RUBRIC
from app.schemas import CouncilMember, CouncilRequest, CouncilResponse, Usage
from app.tracing import get_tracer

logger = logging.getLogger("model_council.council")

_LABELS = string.ascii_uppercase
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class CouncilError(Exception):
    """Raised when the pipeline cannot produce any answer at all."""


def _strip_fences(text: str) -> str:
    """Remove markdown code fences and, if needed, isolate the outermost JSON object."""
    cleaned = _FENCE_RE.sub("", text).strip()
    if not cleaned.startswith("{"):
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def _parse_critic_json(text: str) -> dict[str, Any]:
    """Parse the critic's response into a dict, tolerating markdown fences.

    Raises:
        ValueError: If no JSON object can be recovered.
    """
    parsed = json.loads(_strip_fences(text))
    if not isinstance(parsed, dict):
        raise ValueError("critic returned JSON that is not an object")
    return parsed


def _merge_usage(target: Usage, usage: dict[str, Any]) -> None:
    """Accumulate one call's token/cost usage into the running total."""
    target.total_tokens += int(usage.get("total_tokens") or 0)
    target.estimated_cost_usd = round(
        target.estimated_cost_usd + float(usage.get("estimated_cost_usd") or 0.0), 6
    )


async def _ask_member(
    label: str,
    model: str,
    request: CouncilRequest,
    usage: Usage,
) -> CouncilMember:
    """Query one council member, capturing failure instead of raising."""
    messages: list[dict[str, str]] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})
    messages.append({"role": "user", "content": request.prompt})

    try:
        content, call_usage, latency_ms = await llm.acomplete(
            model=model, messages=messages, temperature=request.temperature
        )
        _merge_usage(usage, call_usage)
        return CouncilMember(label=label, model=model, answer=content, latency_ms=latency_ms)
    except llm.LLMError as exc:
        logger.warning("council member failed", extra={"model": model, "label": label, "error": str(exc)})
        return CouncilMember(label=label, model=model, error=str(exc))


def _build_critic_messages(request: CouncilRequest, survivors: list[CouncilMember]) -> list[dict[str, str]]:
    """Assemble the critic prompt: question + labelled answers + rubric + JSON contract."""
    answers_block = "\n\n".join(
        f"### Answer {m.label}\n{m.answer}" for m in survivors
    )
    labels = [m.label for m in survivors]
    prompt = (
        "You are an exacting reviewer on an answer-quality panel.\n\n"
        f"## Original question\n{request.prompt}\n\n"
        f"## Candidate answers\n{answers_block}\n\n"
        f"## Rubric\n{RUBRIC}\n"
        "## Output format\n"
        "Return STRICT JSON only — no markdown, no commentary — matching exactly:\n"
        '{"scores": [{"label": "A", "criteria": {"correctness": 1, "completeness": 1, '
        '"clarity": 1, "reasoning": 1, "conciseness": 1}, "total": 5, "notes": "..."}], '
        f'"ranking": {json.dumps(labels)}}}\n'
        f"Include one scores entry per answer ({', '.join(labels)}) and order "
        '"ranking" best to worst.'
    )
    return [{"role": "user", "content": prompt}]


async def _critique(
    request: CouncilRequest,
    critic_model: str,
    survivors: list[CouncilMember],
    usage: Usage,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Score the surviving answers; return (parsed critique, ranking).

    Parsing is defensive: markdown fences are stripped before ``json.loads``
    and one retry is made with an explicit "return only valid JSON"
    instruction. On total failure the critique is None and the ranking falls
    back to submission order.
    """
    fallback_ranking = [m.label for m in survivors]
    messages = _build_critic_messages(request, survivors)

    for attempt in (1, 2):
        try:
            # temperature 0 keeps the critic deterministic and JSON-shaped
            content, call_usage, _ = await llm.acomplete(model=critic_model, messages=messages, temperature=0.0)
            _merge_usage(usage, call_usage)
        except llm.LLMError as exc:
            logger.warning("critic call failed", extra={"attempt": attempt, "error": str(exc)})
            break

        try:
            critique = _parse_critic_json(content)
        except ValueError as exc:
            logger.warning("critic returned invalid JSON", extra={"attempt": attempt, "error": str(exc)})
            messages = messages + [
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": "That was not valid JSON. Return only valid JSON matching the "
                    "requested schema — no markdown fences, no prose.",
                },
            ]
            continue

        ranking = [str(label) for label in critique.get("ranking", []) if str(label) in fallback_ranking]
        ranking += [label for label in fallback_ranking if label not in ranking]
        return critique, ranking

    logger.warning("critique unavailable; falling back to submission-order ranking")
    return None, fallback_ranking


async def _synthesize(
    request: CouncilRequest,
    synthesizer_model: str,
    survivors: list[CouncilMember],
    critique: dict[str, Any] | None,
    ranking: list[str],
    usage: Usage,
) -> str:
    """Produce the final answer, falling back to the top-ranked raw answer on failure."""
    answers_block = "\n\n".join(f"### Answer {m.label} (model: {m.model})\n{m.answer}" for m in survivors)
    critique_block = (
        json.dumps(critique, indent=2) if critique is not None else "(critique unavailable)"
    )
    prompt = (
        "You are the synthesizer for a council of AI models.\n\n"
        f"## Original question\n{request.prompt}\n\n"
        f"## Council answers\n{answers_block}\n\n"
        f"## Critic ranking (best to worst)\n{json.dumps(ranking)}\n\n"
        f"## Critic scores and notes\n{critique_block}\n\n"
        "Write the single best possible answer to the original question. Merge the "
        "strongest elements of the council answers, correct every flaw the critic "
        "flagged, and resolve any contradictions between answers. Respond with the "
        "final answer only — do not mention the council, the critic, or this process."
    )
    messages: list[dict[str, str]] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})
    messages.append({"role": "user", "content": prompt})

    try:
        content, call_usage, _ = await llm.acomplete(
            model=synthesizer_model, messages=messages, temperature=request.temperature
        )
        _merge_usage(usage, call_usage)
        return content
    except llm.LLMError as exc:
        logger.warning("synthesizer failed; returning top-ranked answer", extra={"error": str(exc)})
        by_label = {m.label: m for m in survivors}
        return by_label[ranking[0]].answer or ""


async def run_council(request: CouncilRequest) -> CouncilResponse:
    """Run the full fan-out → critique → synthesis pipeline for one request.

    Raises:
        CouncilError: If every council member fails (nothing to critique).
    """
    settings = get_settings()
    council_models = request.council_models or settings.council_models_list
    critic_model = request.critic_model or settings.critic_model
    synthesizer_model = request.synthesizer_model or settings.synthesizer_model
    usage = Usage()

    trace = get_tracer().start_trace(
        name="model-council",
        input={"prompt": request.prompt, "system": request.system},
        metadata={
            "council_models": council_models,
            "critic_model": critic_model,
            "synthesizer_model": synthesizer_model,
        },
    )

    # Stage 1 — fan-out (parallel)
    fanout_span = trace.span(name="fan-out", input={"models": council_models})
    members = list(
        await asyncio.gather(
            *(
                _ask_member(_LABELS[i], model, request, usage)
                for i, model in enumerate(council_models)
            )
        )
    )
    fanout_span.end(output=[m.model_dump() for m in members])

    survivors = [m for m in members if m.error is None]
    if not survivors:
        trace.end(output={"error": "all council members failed"})
        raise CouncilError("all council members failed; no answers to review")

    # Stage 2 — critique
    critique_span = trace.span(name="critique", input={"model": critic_model, "answers": len(survivors)})
    critique, ranking = await _critique(request, critic_model, survivors, usage)
    critique_span.end(
        output={"ranking": ranking, "parsed": critique is not None},
        level=None if critique is not None else "WARNING",
        status_message=None if critique is not None else "critic JSON unparseable; fallback ranking",
    )

    # Stage 3 — synthesis
    synthesis_span = trace.span(name="synthesis", input={"model": synthesizer_model, "ranking": ranking})
    final_answer = await _synthesize(request, synthesizer_model, survivors, critique, ranking, usage)
    synthesis_span.end(output=final_answer)

    trace.end(output=final_answer)
    return CouncilResponse(
        final_answer=final_answer,
        ranking=ranking,
        council=members,
        critique=critique,
        trace_url=trace.url,
        usage=usage,
    )
