"""Orchestration tests for app.council with the LLM layer fully mocked."""

import json
from typing import Any

import pytest

from app import llm
from app.council import CouncilError, _parse_critic_json, run_council
from app.schemas import CouncilRequest
from tests.conftest import CRITIC_JSON, make_fake_acomplete

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_happy_path_full_pipeline(happy_llm: list[dict[str, Any]]) -> None:
    result = await run_council(CouncilRequest(prompt="What is the capital of France?"))

    assert result.final_answer == "the synthesized answer"
    assert result.ranking == ["B", "A", "C"]
    assert [m.label for m in result.council] == ["A", "B", "C"]
    assert [m.model for m in result.council] == ["claude", "gemini", "gpt"]
    assert all(m.error is None and m.answer and m.latency_ms is not None for m in result.council)
    assert result.critique == CRITIC_JSON
    # 3 members + 1 critic + 1 synthesizer
    assert len(happy_llm) == 5
    assert result.usage.total_tokens == 3 * 10 + 20 + 30
    assert result.usage.estimated_cost_usd == pytest.approx(0.008)


async def test_fanout_runs_all_members_and_passes_system_prompt(happy_llm: list[dict[str, Any]]) -> None:
    await run_council(CouncilRequest(prompt="q", system="be terse", temperature=0.3))

    member_calls = [c for c in happy_llm if c["messages"][-1]["content"] == "q"]
    assert {c["model"] for c in member_calls} == {"claude", "gemini", "gpt"}
    for call in member_calls:
        assert call["messages"][0] == {"role": "system", "content": "be terse"}
        assert call["temperature"] == 0.3


async def test_one_dead_member_degrades_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    critic = dict(CRITIC_JSON, ranking=["C", "A"])
    critic["scores"] = [s for s in CRITIC_JSON["scores"] if s["label"] in ("A", "C")]
    fake, _ = make_fake_acomplete(
        answers={"claude": "claude answer", "gpt": "gpt answer"},
        critic_payloads=[json.dumps(critic)],
        failures={"gemini": "HTTP 500 from provider"},
    )
    monkeypatch.setattr(llm, "acomplete", fake)

    result = await run_council(CouncilRequest(prompt="q"))

    dead = next(m for m in result.council if m.model == "gemini")
    assert dead.error == "HTTP 500 from provider"
    assert dead.answer is None
    assert result.ranking == ["C", "A"]  # dead member's label excluded
    assert result.final_answer == "the synthesized answer"


async def test_all_members_dead_raises_council_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake, _ = make_fake_acomplete(
        answers={},
        critic_payloads=[],
        failures={"claude": "down", "gemini": "down", "gpt": "down"},
    )
    monkeypatch.setattr(llm, "acomplete", fake)

    with pytest.raises(CouncilError):
        await run_council(CouncilRequest(prompt="q"))


async def test_critic_markdown_fences_are_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    fenced = "```json\n" + json.dumps(CRITIC_JSON) + "\n```"
    fake, calls = make_fake_acomplete(
        answers={"claude": "a", "gemini": "b", "gpt": "c"},
        critic_payloads=[fenced],
    )
    monkeypatch.setattr(llm, "acomplete", fake)

    result = await run_council(CouncilRequest(prompt="q"))

    assert result.critique == CRITIC_JSON
    assert len(calls) == 5  # no retry was needed


async def test_critic_bad_json_retries_once_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    fake, calls = make_fake_acomplete(
        answers={"claude": "a", "gemini": "b", "gpt": "c"},
        critic_payloads=["I think answer B is best!", json.dumps(CRITIC_JSON)],
    )
    monkeypatch.setattr(llm, "acomplete", fake)

    result = await run_council(CouncilRequest(prompt="q"))

    assert result.critique == CRITIC_JSON
    assert result.ranking == ["B", "A", "C"]
    assert len(calls) == 6  # 3 members + 2 critic attempts + 1 synthesizer
    retry_prompt = calls[-2]["messages"][-1]["content"]
    assert "only valid JSON" in retry_prompt


async def test_critic_unparseable_twice_falls_back_to_submission_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, _ = make_fake_acomplete(
        answers={"claude": "a", "gemini": "b", "gpt": "c"},
        critic_payloads=["not json", "still not json"],
    )
    monkeypatch.setattr(llm, "acomplete", fake)

    result = await run_council(CouncilRequest(prompt="q"))

    assert result.critique is None
    assert result.ranking == ["A", "B", "C"]
    assert result.final_answer == "the synthesized answer"


async def test_custom_models_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    critic = dict(CRITIC_JSON, ranking=["A", "B"])
    fake, calls = make_fake_acomplete(
        answers={"m1": "one", "m2": "two"},
        critic_payloads=[json.dumps(critic)],
    )
    monkeypatch.setattr(llm, "acomplete", fake)

    result = await run_council(
        CouncilRequest(
            prompt="q", council_models=["m1", "m2"], critic_model="m3", synthesizer_model="m4"
        )
    )

    assert [m.model for m in result.council] == ["m1", "m2"]
    assert {c["model"] for c in calls} == {"m1", "m2", "m3", "m4"}
    assert result.ranking == ["A", "B"]


def test_parse_critic_json_recovers_object_from_prose() -> None:
    text = 'Here you go:\n```json\n{"ranking": ["A"], "scores": []}\n```\nHope that helps!'
    assert _parse_critic_json(text) == {"ranking": ["A"], "scores": []}

    with pytest.raises(ValueError):
        _parse_critic_json("no json here at all")
