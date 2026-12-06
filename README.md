# Context-Aware Conversational Agent (CACA)

An applied NLP prototype for exploring conversation state, intent recognition, sentiment-informed responses and transformer-based dialogue.

The original single-file experiment is preserved in the Git history. This refactor introduces a bounded conversation store, a structured API, a browser interface, and independently testable components. It is a local demonstration, not a production assistant.

## What it does

- Creates isolated conversation IDs and retains recent user/assistant turns.
- Remembers explicitly provided names and favourite colours and recalls them across turns.
- Uses a transparent rule-based intent/sentiment baseline and a small dialogue policy.
- Offers an optional DialoGPT backend for open-ended dialogue, passing bounded conversation history to the model.
- Labels response sources and falls back to the baseline if inference fails.
- Expires idle sessions, limits memory, and allows explicit deletion.

The baseline recognises a deliberately narrow set of language patterns. It is not a trained intent, sentiment or named-entity model. The original prototype's general NER component is not retained in the current interface; entity extraction here is limited to explicit personal preferences. No external model is needed in baseline mode.

## Run locally

Python 3.10 or newer. Create a virtual environment and install the project from its root:

```sh
python -m venv .venv
# Activate .venv (shell-specific), then:
python -m pip install -e ".[dev]"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the Conversation Lab or http://127.0.0.1:8000/docs for the API.

Try: **My name is Alex.** Then **Hello!** Then **What is my name?** Start a new chat and repeat the question to demonstrate session isolation.

Optional transformer backend:

```sh
python -m pip install -e ".[model]"
CACA_BACKEND=dialogpt python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

On PowerShell, set `$env:CACA_BACKEND="dialogpt"` before running uvicorn. Model weights are downloaded on first open-ended inference; this requires network access, disk space and sufficient RAM. The backend uses greedy generation and bounded input tokens. Model quality and latency remain to be evaluated; the model can produce irrelevant or inappropriate responses.

## Architecture

```mermaid
flowchart TD
    UI[Browser or API client] --> API[FastAPI validation]
    API --> Agent[Conversation agent]
    Agent --> State[Bounded session state]
    Agent --> NLP[Rule-based intent and sentiment]
    Agent --> Policy[Recall and dialogue policy]
    Policy --> Generator[Optional response backend]
    Generator --> Agent
    Agent --> API
```

| Path | Purpose |
| --- | --- |
| caca/api.py | HTTP schema, routes and local UI |
| caca/agent.py | Conversation lifecycle, memory and response policy |
| caca/nlp.py | Baseline intent, sentiment and explicit entity extraction |
| caca/generation.py | Backend interface, fallback and optional DialoGPT |
| caca/web/index.html | Browser demonstration |
| tests/ | Unit and API integration tests |
| evaluation/run.py | Small, deterministic baseline smoke benchmark |

## API

POST /chat with JSON containing `message` (1–1000 characters) and an optional `conversation_id` UUID. Omit the identifier for a new session; reuse the returned ID to continue. Unknown or expired IDs return 404. DELETE /conversations/{conversation_id} clears that conversation. GET /health reports the configured backend, not model readiness.

## Evaluation

```sh
python -m pytest -q
python -m evaluation.run
```

Tests cover input validation, memory, session isolation, correction, expiry, fallback, and the HTTP interface. The smoke benchmark uses hand-authored examples; its match counts are not estimates of generalisation. Independent labelled datasets, model comparison, latency measurement and human response assessment are future evaluation work.

## Limitations and privacy

State is in memory, process-local and lost on restart. Sessions expire after one hour of inactivity and retain at most eight turns by default. Up to 128 sessions are held; the oldest may be evicted. A shared lock serialises inference, intentionally simplifying state safety for this demonstration. Do not expose this service publicly without authentication, rate limiting, transport security, moderation and a production storage design. Conversation IDs are bearer-like identifiers, not authentication. Avoid entering confidential information. No promise of clinical, factual or safety reliability is made.

## Development history

Original project: Leonard Onyiriuba. December 2026 refactor prepared with AI assistance; new capabilities are not claims about the original version. Original code is available in prior commits.
