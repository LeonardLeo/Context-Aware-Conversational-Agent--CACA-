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


## Iteration 4: supervised dialogue acts, entity evaluation and editable context

The initial supervised classifier and external NER benchmark completed on 6 December 2026 at commit `01488bda5ef47af05b5d80ee83fab4614e39b087`. DailyDialog uses the final utterance in each dialogue prefix, with the original train (87,170), validation (8,069) and test (7,740) splits. The initial logistic regression model was unweighted and used hashed unigram/bigram features.

| Metric | Unfiltered | Selective (validation threshold 0.60, margin 0.20) |
| --- | ---: | ---: |
| Accuracy including abstentions | 0.7539 | 0.6213 |
| Macro F1 | 0.6493 | 0.5752 |
| Coverage | 1.0000 | 0.7486 |
| Accuracy among accepted predictions | 0.7539 | 0.8300 |

Confusion counts (selective):

| Actual / predicted | Commissive | Directive | Inform | Question | Uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Commissive | 97 | 28 | 291 | 12 | 290 |
| Directive | 6 | 453 | 209 | 81 | 529 |
| Inform | 29 | 47 | 2639 | 67 | 752 |
| Question | 1 | 46 | 168 | 1620 | 375 |

The classifier is an optional diagnostic, not the application memory policy. It predicts four dialogue acts rather than the earlier zero-shot intent taxonomy; these are not directly comparable benchmarks. Minority-class recall, especially commissive, is weak. A subsequent experiment compares unweighted and balanced logistic regression using validation macro F1, and selects abstention thresholds on validation only.

External NER: 100 English MultiNERD test records sampled from the first 600 eligible records (seed 42). Exact spans and types for PER, LOC and ORG only were scored. The source data is research-only CC BY-NC-SA 4.0 and no source text is redistributed. Results are not a representative full test-set estimate; annotations may be noisy.

| Type | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PER | 17 | 19 | 8 | 0.4722 | 0.6800 | 0.5574 |
| LOC | 51 | 6 | 4 | 0.8947 | 0.9273 | 0.9107 |
| ORG | 24 | 6 | 2 | 0.8000 | 0.9231 | 0.8571 |
| Micro | 92 | 31 | 14 | 0.7480 | 0.8679 | 0.8035 |

33 regression tests passed on Python 3.10 and 3.12. Both baseline and Qwen Chromium browser checks passed. Raw Qwen diagnostics still failed the updated-preference example (4/5 keyword matches); explicit application memory handles the tested correction independently. Memory deletion clears backend history, not the visible browser transcript. The optional supervised model was evaluated through portable inference; the prior full-model browser run used the zero-shot diagnostic, not this artifact.

- [Supervised classifier and NER evaluation](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47595236375)
- [Full application evaluation](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47595236372)
- [Regression checks](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47595236322)

Datasets: [DailyDialog mirror](https://huggingface.co/datasets/DeepPavlov/daily_dialog), [MultiNERD](https://huggingface.co/datasets/Babelscape/multinerd). These external datasets have different domains from live assistant use. The model-selection and threshold experiment is not a new independent test set; future validation should use a fresh corpus.


### Class-weighted follow-up (verified)

The validation-selected balanced word-feature model improved selective macro F1 from 0.5752 to 0.6590; accuracy including abstention improved from 0.6213 to 0.6987, while coverage increased from 0.7486 to 0.9837. Accuracy conditional on acceptance declined from 0.8300 to 0.7103. Commissive recall increased from 97/718 to 427/718; directive recall increased from 453/1278 to 870/1278. Inform recall declined from 2639/3534 to 2334/3534. This is a trade-off, not a universal improvement. Both class weighting and the acceptance rule changed, so their contributions are not isolated. [Run](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47595562193).


## Iteration 5: richer dialogue features and NER aggregation

Verified from [the comparison run](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47596160158), using the same DailyDialog train/validation/test splits. Four logistic regression configurations were compared on validation macro F1. Word/character balanced was selected (validation macro F1 0.7089); test selective macro F1 0.7055, accuracy 0.7593, coverage 0.9951, accepted accuracy 0.7630. Previous balanced word-only selective macro F1 was 0.6590. The repeated test split is a development benchmark, not a fresh independent assessment. Commissive, directive, inform and question correct predictions are 444/718, 887/1278, 2543/3534 and 2003/2210 respectively.

NER aggregation and person-confidence threshold were selected using 100 validation records (four aggregation strategies and six thresholds). The selected average aggregation, threshold 0, was compared with simple aggregation, threshold 0, on the same 100 test records sampled after skipping the first 600 eligible English test records. Results:

| Metric | Simple | Average |
| --- | ---: | ---: |
| Person F1 | 0.7069 | 0.9615 |
| Location F1 | 0.7748 | 0.9515 |
| Organisation F1 | 0.9362 | 0.9778 |
| Micro F1 | 0.7737 | 0.9603 |
| Precision | 0.7067 | 0.9453 |
| Recall | 0.8548 | 0.9758 |

True/false-positive/false-negative counts changed from 106/44/18 to 121/7/3. Person counts changed from 41/24/10 to 50/3/1. The application now defaults to average aggregation. This experiment is limited to 100 bounded English test records and three entity types from MultiNERD; it does not establish performance on all conversational language. Earlier NER samples and results remain separate.

36 regression tests passed on both Python 3.10 and 3.12 in [the regression run](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47596305005). Baseline Firefox browser checks also passed. Integrated classifier/browser, resource and accessibility results must be verified from their own runs. The local API adds body-size limits, malformed-origin handling and a restrictive local content policy (inline scripts/styles remain permitted); this is not a production security certification.


## Final five-round review (6 December 2026)

The implementation is fixed at commit `eec2bc90363b2f9c71d064f2ae3014f29d1754a8`. The five checkpoint suites passed independently on Python 3.12: 50, 53, 58, 60 and 61 tests respectively. The final 61-test suite passed on both Python 3.10 and 3.12. Checkpoint 1 tightened recall routing and correction; checkpoint 2 protected literal chat role delimiters and added application dialogue probes; checkpoint 3 validated classification scores and introduced a fresh sentiment selection experiment; checkpoint 4 bounded local inference admission and measured per-stage response timing; checkpoint 5 separated static assets, tightened the content security policy and redesigned the browser workspace.

### Application-level dialogue comparison

Both Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct completed six hand-authored grounded recall cases and six open-ended generation cases. The six recall cases were resolved by the explicit dialogue policy, not the language model. All six open-ended responses for each model were non-empty and came from the transformer. The mean measured open-ended response times were 3.45 and 8.82 seconds respectively on separate hosted CPU runners, with different output lengths. Neither model consistently followed exact suggestion-count instructions. The smaller model sometimes duplicated the empathy prefix, and the larger model sometimes gave more useful contextual suggestions, but it did not demonstrate a clear overall advantage on this small diagnostic set. Retain 0.5B as the default transformer model; the 1.5B candidate remains optional. This is not a broad semantic quality benchmark.

### Expanded sentiment evaluation

The RoBERTa sentiment model was evaluated using 180 validation examples and 300 fresh balanced test examples, excluding the original 90 test examples. Selection on validation macro F1 chose threshold 0.50, margin 0.00, subject to at least 80% coverage.

| Metric | Existing 0.55/0.10 | Selected 0.50/0.00 |
| --- | ---: | ---: |
| Overall accuracy | 0.7000 | 0.7367 |
| Macro F1 | 0.7390 | 0.7531 |
| Coverage | 0.8933 | 0.9567 |
| Accepted accuracy | 0.7836 | 0.7700 |
| Abstentions | 32 | 13 |

The more conservative threshold remains the default. The selected configuration is available through environment variables. Test results may overlap with pretrained model training data; no independence or general conversational accuracy claim is made.

### Browser and reproducibility checks

Baseline Chromium and Firefox desktop/mobile tests passed. The final Qwen browser tests with pretrained diagnostics passed on both viewports; real browser screenshots were captured. The interface separates policy signals and trained diagnostics, displays per-stage timing, and includes direct memory clearing. The final combined supervised-classifier/axe/resource workflow also passed. Automated axe-core WCAG A/AA checks reported zero detected violations at desktop and mobile dimensions. On a four-request CPU profile, cold wall time was 9.09 s, warm wall times were 5.70, 4.40 and 3.96 s (median 4.40 s); peak process RSS was 3359.25 MiB (3.28 GiB). Warm diagnostics took 84.5–87.0 ms and policy/generation took 3.88–5.62 s. These timings are indicative, not controlled hardware comparisons or concurrency benchmarks. The integrated evidence archive contains screenshots, the measured profile, the immutable model manifest and exact package versions. No full production security, performance, or accessibility certification is implied. The implementation uses same-origin static scripts and styles and local request admission controls, not a public deployment architecture.

- [Five checkpoint suites, both Qwen candidates and expanded sentiment evaluation](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47597593194)
- [Python 3.10 and 3.12 regression tests](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47597593148)
- [Qwen and baseline browser tests and screenshots](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47597593102)
- [Supervised dialogue-act, NER and integrated browser workflow](https://github.com/LeonardLeo/Context-Aware-Conversational-Agent--CACA-/actions/runs/47597593109)

The project is a local applied NLP research prototype, with deterministic memory, supervised dialogue-act classification, pretrained sentiment and entity diagnostics, and selectable local generation backends. It does not establish production readiness or general-purpose conversational intelligence.
