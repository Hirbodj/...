"""API-level tests using FastAPI's TestClient (LLM + gateway probe mocked)."""

from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.main import app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def test_council_happy_path(client: TestClient, happy_llm: list[dict[str, Any]]) -> None:
    response = client.post("/council", json={"prompt": "Why is the sky blue?"})

    assert response.status_code == 200
    body = response.json()
    assert body["final_answer"] == "the synthesized answer"
    assert body["ranking"] == ["B", "A", "C"]
    assert len(body["council"]) == 3
    assert body["council"][0] == {
        "label": "A",
        "model": "claude",
        "answer": "answer from claude",
        "error": None,
        "latency_ms": 20,
    }
    assert body["critique"]["ranking"] == ["B", "A", "C"]
    assert body["trace_url"] is None  # Langfuse not configured in tests
    assert body["usage"]["total_tokens"] == 80
    assert response.headers["x-request-id"]


def test_council_missing_prompt_is_422(client: TestClient) -> None:
    response = client.post("/council", json={"system": "hi"})
    assert response.status_code == 422


def test_council_empty_prompt_is_422(client: TestClient) -> None:
    response = client.post("/council", json={"prompt": ""})
    assert response.status_code == 422


def test_council_bad_temperature_is_422(client: TestClient) -> None:
    response = client.post("/council", json={"prompt": "q", "temperature": 9})
    assert response.status_code == 422


def test_council_all_models_dead_is_502(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def always_fail(*args: Any, **kwargs: Any) -> Any:
        raise llm.LLMError("gateway exploded", status_code=500)

    monkeypatch.setattr(llm, "acomplete", always_fail)

    response = client.post("/council", json={"prompt": "q"})
    assert response.status_code == 502
    assert "failed" in response.json()["detail"]


def test_health_reports_gateway_state(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def gateway_up() -> bool:
        return True

    monkeypatch.setattr(llm, "check_gateway", gateway_up)
    body = client.get("/health").json()
    assert body == {"status": "ok", "litellm_reachable": True}

    async def gateway_down() -> bool:
        return False

    monkeypatch.setattr(llm, "check_gateway", gateway_down)
    body = client.get("/health").json()
    assert body == {"status": "ok", "litellm_reachable": False}
