# Model Council

A production-ready multi-agent adversarial-review microservice. One prompt is
answered independently by three frontier models **in parallel**, critiqued by a
fourth model against a fixed rubric, then synthesized into a single best answer
by a fifth. All LLM traffic routes through a self-hosted
[LiteLLM](https://docs.litellm.ai/) gateway; every run is traced end-to-end in
[Langfuse](https://langfuse.com/).

## Architecture

```
                            ┌──────────────────────────────────────────────┐
                            │              model-council :8080             │
  POST /council             │                                              │
  ───────────────►  FastAPI │  1. FAN-OUT (asyncio.gather, parallel)       │
                            │       ├── "claude"  ──┐                      │
                            │       ├── "gemini"  ──┤ answers A/B/C        │
                            │       └── "gpt"     ──┘ (a dead member is    │
                            │                          recorded, not fatal)│
                            │  2. CRITIQUE ("claude")                      │
                            │       rubric scores 1-5 + ranking,           │
                            │       strict JSON w/ defensive parse + retry │
                            │  3. SYNTHESIS ("gpt")                        │
                            │       best answer merged from A/B/C + notes  │
                            └───────────────┬──────────────────────────────┘
                                            │ OpenAI-compatible /chat/completions
                                            ▼
                            ┌──────────────────────────────────────────────┐
                            │            LiteLLM gateway :4000             │
                            │  alias "claude" → anthropic/claude-opus-4-8  │
                            │  alias "gemini" → gemini/gemini-3.1-pro      │
                            │  alias "gpt"    → openai/gpt-5.5             │
                            └───────┬──────────────┬──────────────┬────────┘
                                    ▼              ▼              ▼
                                Anthropic       Google         OpenAI

          traces (fan-out / critique / synthesis spans under one trace)
          model-council ───────────► Langfuse :3000 ───► Postgres
```

## Quickstart

```bash
cp .env.example .env        # then paste your provider API keys into .env
docker compose up --build -d
```

- Model Council API → http://localhost:8080 (docs at `/docs`)
- LiteLLM gateway   → http://localhost:4000
- Langfuse UI       → http://localhost:3000

Check health (includes LiteLLM reachability):

```bash
curl -s http://localhost:8080/health
# {"status":"ok","litellm_reachable":true}
```

### Enable tracing (optional)

Tracing is a no-op until keys exist. Open http://localhost:3000, sign up,
create a project, and copy the `pk-lf-...` / `sk-lf-...` keys into
`LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` in `.env`, then
`docker compose up -d model-council` to restart the service. Every `/council`
response then carries a `trace_url` linking to a trace with nested
`fan-out` / `critique` / `synthesis` spans.

## Example request

```bash
curl -s http://localhost:8080/council \
  -H "Content-Type: application/json" \
  -d '{
        "prompt": "Explain the CAP theorem and when to prefer AP over CP.",
        "system": "You are a pragmatic distributed-systems engineer.",
        "temperature": 0.7
      }' | jq
```

Response shape (full audit trail — nothing is a black box):

```json
{
  "final_answer": "…the synthesized best answer…",
  "ranking": ["B", "A", "C"],
  "council": [
    {"label": "A", "model": "claude", "answer": "…", "error": null, "latency_ms": 1834},
    {"label": "B", "model": "gemini", "answer": "…", "error": null, "latency_ms": 1420},
    {"label": "C", "model": "gpt",    "answer": null, "error": "model 'gpt' returned HTTP 500: …", "latency_ms": null}
  ],
  "critique": {"scores": [{"label": "A", "criteria": {"correctness": 5, "...": 4}, "total": 22, "notes": "…"}], "ranking": ["B", "A"]},
  "trace_url": "http://localhost:3000/project/…/traces/…",
  "usage": {"total_tokens": 4182, "estimated_cost_usd": 0.0921}
}
```

You can override any stage per request: `council_models`, `critic_model`,
`synthesizer_model`, `temperature`.

## Failure semantics

| Failure                          | Behaviour                                                        |
| -------------------------------- | ---------------------------------------------------------------- |
| One council model errors         | Recorded in `council[].error`; pipeline continues with survivors |
| **All** council models error     | `502` with detail                                                |
| Critic returns non-JSON          | Fences stripped; one retry with "return only valid JSON"         |
| Critic unusable after retry      | `critique: null`, ranking falls back to submission order         |
| Synthesizer errors               | Top-ranked raw council answer returned as `final_answer`         |
| Langfuse missing/misconfigured   | Tracing silently no-ops; `trace_url: null`                       |

## Adding a per-client virtual key in LiteLLM

The gateway is protected by `LITELLM_MASTER_KEY`. Mint a scoped key with its
own budget so individual clients never hold the master key:

```bash
curl -s http://localhost:4000/key/generate \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{
        "key_alias": "team-research",
        "models": ["claude", "gemini", "gpt"],
        "max_budget": 25.0,
        "budget_duration": "30d",
        "rpm_limit": 60
      }'
```

The response contains a fresh `sk-...` key — hand that to the client (or set it
as `LITELLM_API_KEY` for this service) and LiteLLM enforces the $25/30-day
budget and 60 rpm limit. Persisting keys across gateway restarts requires
giving LiteLLM a database (`DATABASE_URL` env var on the `litellm` service).

## Development

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v                      # zero network, zero API cost — LLM layer is mocked
uvicorn app.main:app --reload --port 8080   # against a running LiteLLM
```

Configuration is entirely env-driven (see `app/config.py` and `.env.example`).
Logs are structured JSON with a per-request `request_id`, echoed back in the
`X-Request-ID` response header.

## Layout

```
app/
  main.py       FastAPI app, /council + /health, JSON logging, request ids
  config.py     pydantic-settings, all config from env vars
  council.py    orchestration: fan-out → critique → synthesis
  llm.py        async LiteLLM client (acomplete) + typed LLMError
  schemas.py    Pydantic v2 request/response models
  rubric.py     the critic's scoring rubric
  tracing.py    Langfuse init + span helpers (no-op without keys)
tests/          pytest suite with the LLM layer fully mocked
```
