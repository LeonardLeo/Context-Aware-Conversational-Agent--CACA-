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

## Iteration 3: selective classification and complete-response generation

Verified on 6 December 2026, commit `f41600778967ad18ac6242ae294eef401e6983e8`.

### External sentiment evaluation

A seed-42 balanced sample of 90 observations (30 per class) from the TweetEval sentiment test split was evaluated with CardiffNLP Twitter-RoBERTa sentiment-latest. Acceptance required a top score of at least 0.55 and a margin of at least 0.10.

- Overall accuracy including abstentions: 63/90 (70.0%).
- Accepted predictions: 79/90 (87.8% coverage).
- Selective accuracy: 63/79 (79.7%).
- Macro F1 including abstentions as false negatives: 0.7465.
- Incorrect accepted predictions: 16; abstentions: 11.

| Actual / predicted | Negative | Neutral | Positive | Uncertain |
| --- | ---: | ---: | ---: | ---: |
| Negative | 21 | 5 | 0 | 4 |
| Neutral | 2 | 20 | 5 | 3 |
| Positive | 1 | 3 | 22 | 4 |

The external dataset is not guaranteed independent of the pretrained model's training data. A balanced tweet sample does not represent all conversational inputs. Thresholds were not calibrated on an independent validation set.

The four previous diagnostic examples now have appropriate positive, negative, neutral and neutral sentiment labels. Zero-shot intent abstained on all four; coverage is insufficient and needs labelled evaluation.

### Generation and application

Revised Qwen prompts and response completion handling produced 12/12 non-empty answers, no exact echoes, no visibly truncated answers, four of five context keyword matches and mean warm response time 1.511 seconds (warm-up 13.083 seconds). The changed-preference model-only answer incorrectly returned tea rather than coffee; the separate application memory regression tests pass. The direct-question example returned three suggestions when asked for two. These are diagnostic examples, not general accuracy estimates. Hardware and response lengths differ across runs.

29 distinct regression tests passed under Python 3.10 and 3.12. Both baseline and Qwen-backed Chromium browser tests passed at 1440 x 900 and 390 x 844. The Qwen browser test explicitly asserted the real transformer response source and the presence of trained diagnostics, rather than relying on fallback responses.

- [Regression workflow](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47594239140)
- [Full evaluation workflow and genuine browser captures](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47594239149)

The host and origin restrictions and security headers are local-demo safeguards, not production authentication. Cross-browser, full accessibility, model revision pinning, resource usage and broader intent/NER evaluation remain outstanding.
