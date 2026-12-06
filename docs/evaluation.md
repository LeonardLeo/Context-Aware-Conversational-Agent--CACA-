# Dialogue and interface evaluation

## Method

A paired diagnostic suite of 12 hand-authored prompts was run against Microsoft DialoGPT-medium and Qwen2.5-0.5B-Instruct on separate GitHub Actions CPU runners. Where history was supplied, the same prompt was also tested without history. These are diagnostic cases, not a representative population benchmark. Model scores are not calibrated probabilities; lexical matches are not semantic correctness.

## Results

| Measure | DialoGPT-medium | Qwen2.5-0.5B-Instruct |
| --- | ---: | ---: |
| Non-empty responses | 12/12 | 12/12 |
| Expected keyword matches with context | 1/5 | 5/5 |
| Expected keyword matches without context | 0/5 | 0/5 |
| Exact echoes | 1/12 | 0/12 |
| Mean warm generation time (seconds) | 0.62 | 5.37 |
| Warm-up (seconds) | 12.525 | 9.854 |

The Qwen model recovered the reading genre, pet name, location and sports preference. Its coffee response contained the expected keyword but failed to attribute the updated preference accurately. Thus four of five recall answers were semantically correct, with one partial/failing answer. The Python advice and follow-up answers were cut off at the generation budget. The planning response contained plausible options but did not explicitly account for the 20-minute constraint.

Qwen is the stronger candidate for open-ended dialogue; DialoGPT remains a comparison baseline. This does not establish production readiness. Timing comparisons are indicative because the two runs used different hosted runners and generated different numbers of tokens.

## Application and browser tests

23 distinct automated tests passed under Python 3.10 and 3.12. Chromium end-to-end tests passed at 1440 x 900 and 390 x 844, including actual message submission, memory display, intent display, retained-turn counter, reset, no horizontal overflow and no uncaught JavaScript errors. These browser tests used the rule-based backend. The transformer was evaluated separately.

## Trained NLP diagnostics

Four diagnostic inputs were evaluated using pretrained SST-2 sentiment, zero-shot intent, and NER pipelines. London, Sarah, Microsoft and Seattle were extracted as expected. Binary sentiment incorrectly labelled a neutral hotel request negative (0.995 model score), while the zero-shot intent classifier misclassified praise as farewell (0.309). The diagnostics are therefore informational and do not override explicit memory policy. A neutral-aware sentiment classifier and independent annotated evaluation are needed.

## Reproducibility

- [DialoGPT diagnostic run](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47592750704)
- [Qwen, trained NLP, and browser run](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47593678084)
- [Regression test run](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47593678114)

Run `python -m evaluation.dialogue_quality --backend qwen` or `--backend dialogpt` after installing the model dependencies. The full verbatim outputs are available in the workflow artifacts while retained by GitHub.
