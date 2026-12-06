# Context-Aware Conversational Agent (CACA)

An applied NLP prototype for exploring conversation state, intent recognition, sentiment-informed responses and transformer-based dialogue.

The application combines bounded conversation state, a structured API, a live browser-based conversation inspector, and independently testable components. It is a local demonstration, not a production assistant.

## What it does

- Creates isolated conversation IDs and retains recent user/assistant turns.
- Remembers explicitly provided names, colours, locations, pet names, preferences and reading genres and recalls them across turns.
- Uses a transparent rule-based intent/sentiment baseline and a small dialogue policy.
- Offers a role-aware Qwen2.5 instruction-tuned backend and a DialoGPT comparison baseline for open-ended dialogue.
- Labels response sources and falls back to the baseline if inference fails.
- Expires idle sessions, limits memory, and allows explicit deletion.

The local baseline recognises a narrow set of language patterns. Optional three-class sentiment, zero-shot intent and named-entity models provide separate diagnostics; only explicit first-person statements update memory. No external model is needed in baseline mode.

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
CACA_BACKEND=qwen python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

On PowerShell, set `$env:CACA_BACKEND="qwen"` before running uvicorn. Model weights are downloaded on first open-ended inference; this requires network access, disk space and sufficient RAM. The backend uses greedy generation and bounded input tokens. Select dialogpt instead to reproduce the older baseline. Set CACA_DIAGNOSTICS=1 to enable pretrained diagnostics (additional downloads). Models may produce irrelevant or inappropriate responses; diagnostic scores are not calibrated probabilities. Ambiguous sentiment and intent predictions abstain as uncertain.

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

## Supervised dialogue acts

An optional classifier uses DailyDialog's four communication-act labels (inform, question, directive, commissive), distinct from the rule-based memory policy. Install `.[evaluation]`, run `python -m evaluation.train_dialogue_act`, and set `CACA_DIALOGUE_ACT_MODEL=qa-artifacts/dialogue-act.json` and `CACA_DIAGNOSTICS=1` when starting the app. Without this artifact the zero-shot diagnostic remains available. Training, threshold selection and testing use the dataset's separate splits. The portable JSON contains numeric coefficients, not executable pickle data.

Explicit corrections such as `Actually, I prefer coffee.` update memory. `Forget my name.` deletes that field and clears retained dialogue history; `Forget everything.` clears all facts and history. The browser clears the visible transcript on a successful forget command.

## Release evaluation

The classifier compares word and character n-gram features and class weighting using validation macro F1; the measured comparison selected the balanced word-and-character model. The default NER aggregation is average, selected on validation data. The NER selection experiment chooses aggregation and person-confidence filtering on validation and uses a separate bounded test pool. Full-model browser checks verify the supervised classifier, deletion and safe text rendering; automated accessibility and resource profiling are included. See workflow outputs for measured results.

For reproducible model loading, run `python -m evaluation.resolve_models` after installing model dependencies and set `CACA_MODEL_REVISIONS=model-revisions.json`. Preserve the generated manifest and exact installed-package list from the run; resolving again may pick different revisions.

## Final release candidate

The workspace presents policy decisions, trained predictions, explicit memory and per-stage timing separately. A bounded admission gate returns HTTP 429 when the local inference queue is full. Model control delimiters are escaped in conversation content; this is not a general prompt-injection defence. Static browser assets are served under a same-origin content security policy without inline scripts or styles. The default Qwen model remains 0.5B; the optional 1.5B candidate can be selected with `CACA_QWEN_MODEL=Qwen/Qwen2.5-1.5B-Instruct`, subject to CPU/RAM constraints. The final review workflow compares both candidates and validates sentiment threshold selection on fresh samples. See measured results before treating either candidate or threshold as a verified improvement.

## Evaluation

```sh
python -m pytest -q
python -m evaluation.run
```

Tests cover input validation, memory, session isolation, correction, expiry, fallback, and the HTTP interface. The smoke benchmark uses hand-authored examples; its match counts are not estimates of generalisation. The paired dialogue diagnostic compares context-enabled and context-free generation using the same twelve prompts. Run python -m evaluation.dialogue_quality --backend qwen (or dialogpt). Run python -m evaluation.trained_diagnostics to inspect pretrained signals. A deterministic 90-row balanced sample from the external TweetEval test split is available via python -m evaluation.sentiment_benchmark after installing .[model,evaluation]. Model training overlap is possible; independent human response assessment remains outstanding.

The measured comparison, browser checks and interpretation are documented in [Evaluation results](docs/evaluation.md).

## Limitations and privacy

State is in memory, process-local and lost on restart. Sessions expire after one hour of inactivity and retain at most eight turns by default. Up to 128 sessions are held; the oldest may be evicted. A shared lock serialises inference, intentionally simplifying state safety for this demonstration. Do not expose this service publicly without authentication, rate limiting, transport security, moderation and a production storage design. Conversation IDs are bearer-like identifiers, not authentication. Avoid entering confidential information. No promise of clinical, factual or safety reliability is made.

