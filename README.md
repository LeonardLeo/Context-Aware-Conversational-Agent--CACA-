# Context-Aware Conversational Agent (CACA)

**A local conversational AI lab for exploring language generation, explicit memory and NLP model behaviour.**

CACA combines a transformer-based dialogue engine with a deterministic memory policy and independently evaluated language-analysis components. The browser workspace makes the processing behind each response visible: what the application remembers, how it classifies language, which backend responds and how long each processing stage takes.

[Quick start](#quick-start) · [Architecture](#architecture) · [Benchmarks](#measured-results) · [API](#api) · [Full evaluation](docs/evaluation.md)

## At a glance

| Conversation | Language analysis | Engineering |
| :--- | :--- | :--- |
| Qwen2.5 instruction-tuned generation | Supervised dialogue-act classification | FastAPI and local browser workspace |
| Explicit facts, corrections and deletion | Three-class sentiment analysis | Bounded sessions and request admission |
| Rule-based offline mode and DialoGPT comparison | BERT named entity recognition | Automated tests and reproducible evaluations |

### The Conversation Lab

The workspace separates **response trace**, **trained predictions** and **session memory**. Model scores are displayed alongside their labels, and processing times distinguish generation from language diagnostics.

[**View the genuine desktop and mobile captures in the integrated evaluation archive**](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47597593109/artifacts/15965462566) (GitHub Actions artifact; sign-in and artifact retention apply).

Try this sequence in the application:

| You | CACA |
| --- | --- |
| My name is Alex. | I'll remember that for this conversation. |
| Actually, my name is Jordan. | I'll remember that for this conversation. |
| What is my name? | Your name is Jordan. |
| Forget my name. | I have cleared those remembered facts and the retained conversation history. |

These examples use the explicit memory policy. Open-ended questions use the configured generation backend; their responses are not predetermined.

## Quick start

Python 3.10 or newer. Run these commands from the repository root.

```bash
git clone https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-.git
cd Context-Aware-Conversational-Agent--CACA-
python -m venv .venv
```

Activate the environment:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`

```bash
python -m pip install -e ".[dev]"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [Conversation Lab](http://127.0.0.1:8000) or [interactive API documentation](http://127.0.0.1:8000/docs). The default rule-based mode needs no downloaded model weights.

### Enable transformer generation

Stop the running server, then install the model dependencies:

```bash
python -m pip install -e ".[model]"
```

macOS/Linux:

```bash
CACA_BACKEND=qwen CACA_DIAGNOSTICS=1 python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Windows PowerShell:

```powershell
$env:CACA_BACKEND = "qwen"
$env:CACA_DIAGNOSTICS = "1"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The first inference downloads model weights. Network access, disk space and sufficient RAM are required. Diagnostics can be disabled independently of generation.

### Train the supervised dialogue-act classifier

The application can use a lightweight logistic-regression classifier trained on DailyDialog instead of the optional zero-shot diagnostic.

```bash
python -m pip install -e ".[evaluation]"
python -m evaluation.train_dialogue_act
```

Set `CACA_DIALOGUE_ACT_MODEL=qa-artifacts/dialogue-act.json` and `CACA_DIAGNOSTICS=1` before starting the server (use `export` on macOS/Linux or `$env:` in PowerShell). The exported JSON contains numeric weights; it does not require an executable pickle. The classifier distinguishes inform, question, directive and commissive utterances.

## Architecture

```mermaid
flowchart TD
    UI["Conversation Lab / API client"] --> API["FastAPI · validation · admission"]
    API --> A["Conversation agent"]
    A --> N["Rule-based language analysis"]
    A <--> M["Bounded session state"]
    N --> P["Explicit memory and dialogue policy"]
    P -->|Open-ended dialogue| G["Qwen / DialoGPT / offline fallback"]
    M -->|Recent turns and facts| G
    P -->|Direct recall or memory operation| R["Structured response"]
    G --> R
    A --> D["Optional trained diagnostics"]
    D --> R
    R --> UI
```

| Component | Implementation |
| --- | --- |
| Conversation state | Isolated UUID sessions; recent turns and explicitly supplied facts |
| Memory policy | Conservative extraction, recall, correction and deletion |
| Generation | Role-aware Qwen2.5-0.5B-Instruct; optional 1.5B and DialoGPT-medium |
| Dialogue acts | Hashed word/character n-grams and balanced logistic regression; optional zero-shot fallback when no trained artifact is configured |
| Sentiment | CardiffNLP Twitter-RoBERTa with three labels and configurable abstention |
| Named entities | BERT token classification with average aggregation |
| Browser | Native HTML, CSS and JavaScript; response trace, prediction meters and memory controls |
| Service controls | Local host/origin checks, body-size limit, admission gate and same-origin content policy |

Trained diagnostics are informational. They do not automatically become remembered facts or override the deterministic memory policy.

## Measured results

The final implementation was evaluated with actual model inference, labelled datasets, API tests and real browser sessions.

| Experiment | Result | Evaluation scope |
| --- | ---: | --- |
| Dialogue-act classification | **75.93% accuracy · 0.706 macro F1** | 7,740 DailyDialog test utterances; development benchmark |
| Named entity recognition | **0.960 micro F1** | 100 separately sampled English MultiNERD records; PER, LOC, ORG |
| Sentiment, conservative default | **70.00% accuracy · 0.739 macro F1** | 300 balanced TweetEval test examples, abstentions counted |
| Grounded memory recall | **6/6** | New hand-authored application cases; deterministic policy |
| Open-ended Qwen generation | **6/6 non-empty** | Diagnostic prompts; not a measure of semantic accuracy |
| Regression suite | **61 tests passed** | Each of Python 3.10 and 3.12 (122 executions) |
| Browser verification | **Passed** | Chromium desktop/mobile with all trained components; baseline Firefox desktop/mobile |
| Automated accessibility | **0 detected violations** | Selected axe-core WCAG A/AA rules at two viewport sizes |

### Why these model choices?

The balanced word-and-character dialogue-act model improved selective macro F1 from 0.575 to 0.706 across the development experiments. Average aggregation improved NER micro F1 from 0.774 to 0.960 on the same fresh 100-record test sample.

Qwen2.5-0.5B remains the default transformer because the optional 1.5B model did not show a sufficiently consistent quality advantage in the small diagnostic comparison. The smaller model averaged 3.45 seconds per open-ended response versus 8.82 seconds for 1.5B on separate CPU runners.

The integrated CPU profile measured a **4.40 s warm median response** and **3.28 GiB peak process memory** across four requests. These measurements are indicative, not a controlled hardware or load benchmark.

Read the [complete evaluation report](docs/evaluation.md) for experimental methods, comparison tables, failures, trade-offs and limitations.

## Repository layout

```text
app.py                      ASGI entry point
caca/
  agent.py                  Session lifecycle and dialogue policy
  api.py                    HTTP schemas, routes and service controls
  nlp.py                    Language analysis and explicit fact extraction
  generation.py             Local generation backends
  dialogue_act.py           Portable supervised classifier
  model_config.py           Immutable model revision configuration
  web/                      Conversation Lab (HTML, CSS, JavaScript)
evaluation/                 Training, benchmarks, browser QA and profiling
tests/                      Automated regression tests
docs/evaluation.md           Detailed measured results
.github/workflows/           Continuous integration and evaluation
pyproject.toml               Package and dependency configuration
```

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Report the configured backend |
| POST | `/chat` | Start or continue a conversation |
| DELETE | `/conversations/{conversation_id}` | Remove a conversation |
| GET | `/docs` | Interactive OpenAPI documentation |

Send a JSON request to `POST /chat`:

```json
{
  "message": "My name is Alex."
}
```

Reuse the returned `conversation_id` in the next request. Responses include the generated text, policy intent and sentiment, explicit facts, retained turn count, response source, latency, stage timings and optional trained diagnostics. Unknown sessions return 404, invalid input 422, oversized bodies 413 and busy admission 429.

## Configuration

| Environment variable | Default / purpose |
| --- | --- |
| `CACA_BACKEND` | `baseline`; alternatives: `qwen`, `dialogpt` |
| `CACA_DIAGNOSTICS` | Disabled; set to `1` for trained diagnostics |
| `CACA_QWEN_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct`; supports 1.5B-Instruct |
| `CACA_DIALOGUE_ACT_MODEL` | Optional path to exported classifier JSON |
| `CACA_SENTIMENT_THRESHOLD` | `0.55` |
| `CACA_SENTIMENT_MARGIN` | `0.10` |
| `CACA_NER_AGGREGATION` | `average` |
| `CACA_NER_PERSON_THRESHOLD` | `0` |
| `CACA_MODEL_REVISIONS` | Optional path to immutable model manifest |

## Reproduce the evaluation

```bash
python -m pytest -q
python -m evaluation.run
```

Install `.[model,evaluation]` for the model and dataset experiments.

```bash
python -m evaluation.application_dialogue
python -m evaluation.train_dialogue_act
python -m evaluation.sentiment_selection
python -m evaluation.ner_selection
```

Use `python -m evaluation.resolve_models` to record model commit revisions before inference and set `CACA_MODEL_REVISIONS=model-revisions.json`. Preserve the manifest and installed dependency versions when reproducing a run.

**Execution evidence:** [regression tests](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47597593148) · [model and sentiment comparison](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47597593194) · [full integration, accessibility and resource profile](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47597593109).

## Scope and limitations

CACA is a local research prototype. It is not a production assistant or a general-purpose reasoning benchmark. The small language models can misunderstand constraints or provide incorrect answers; explicit memory supports a limited set of patterns. Benchmark samples are domain-specific, and pretrained-model training overlap is possible. Diagnostic scores are not calibrated probabilities.

Conversation state is process-local and temporary: up to 128 sessions, eight retained turns per session and one-hour idle expiry by default. Forgetting facts clears the retained dialogue history and visible browser transcript; New chat removes the current session. Avoid confidential input.

The service is designed for loopback use. Public deployment requires authentication, transport security, moderation, a production storage design and further security and concurrency testing.

### References

[DailyDialog](https://huggingface.co/datasets/DeepPavlov/daily_dialog) · [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) · [MultiNERD](https://huggingface.co/datasets/Babelscape/multinerd) · [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [DialoGPT](https://huggingface.co/microsoft/DialoGPT-medium) · [Sentiment model](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) · [NER model](https://huggingface.co/dslim/bert-base-NER).

Dataset and model terms apply separately; see their respective cards.
