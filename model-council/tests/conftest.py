"""Shared fixtures: fake LLM layer so tests need zero network and zero API cost."""

import json
from typing import Any, Callable

import pytest

from app import llm

CRITIC_JSON = {
    "scores": [
        {
            "label": label,
            "criteria": {
                "correctness": 4,
                "completeness": 4,
                "clarity": 4,
                "reasoning": 4,
                "conciseness": 4,
            },
            "total": 20,
            "notes": f"solid answer {label}",
        }
        for label in ("A", "B", "C")
    ],
    "ranking": ["B", "A", "C"],
}


def make_fake_acomplete(
    answers: dict[str, str],
    critic_payloads: list[str],
    synth_answer: str = "the synthesized answer",
    failures: dict[str, str] | None = None,
) -> tuple[Callable[..., Any], list[dict[str, Any]]]:
    """Build an async stand-in for llm.acomplete.

    Council-member calls answer from ``answers`` (or raise per ``failures``);
    critic calls pop payloads from ``critic_payloads`` in order; the
    synthesizer (recognised by "synthesizer" in its prompt) returns
    ``synth_answer``. Every call is appended to the returned ``calls`` list.
    """
    failures = failures or {}
    calls: list[dict[str, Any]] = []
    critic_queue = list(critic_payloads)

    async def fake_acomplete(
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> tuple[str, dict[str, Any], int]:
        calls.append({"model": model, "messages": messages, "temperature": temperature})
        last = messages[-1]["content"]
        if "You are the synthesizer" in last:
            return synth_answer, {"total_tokens": 30, "estimated_cost_usd": 0.003}, 40
        if "exacting reviewer" in last or "Return only valid JSON" in last:
            return critic_queue.pop(0), {"total_tokens": 20, "estimated_cost_usd": 0.002}, 30
        if model in failures:
            raise llm.LLMError(failures[model], model=model, status_code=500)
        return answers[model], {"total_tokens": 10, "estimated_cost_usd": 0.001}, 20

    return fake_acomplete, calls


@pytest.fixture
def happy_llm(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Patch llm.acomplete so all three members, critic, and synthesizer succeed."""
    fake, calls = make_fake_acomplete(
        answers={"claude": "answer from claude", "gemini": "answer from gemini", "gpt": "answer from gpt"},
        critic_payloads=[json.dumps(CRITIC_JSON)],
    )
    monkeypatch.setattr(llm, "acomplete", fake)
    return calls
