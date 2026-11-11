# SignalDesk evaluation

**Public BANKING77 benchmark; no private customer data or live deployment.**

| Measure | Held-out result |
|---|---:|
| Official test examples | 3,080 |
| Intents | 77 |
| Label-overlap baseline accuracy | 31.46% |
| TF-IDF + logistic regression accuracy | 87.89% |
| Macro F1 | 0.8791 |
| Fraction routed at validation-selected threshold | 90.84% |
| Precision among routed examples | 92.03% |
| Wilson 95% precision lower bound on test | 90.97% |
| Wrong automatic routes | 223 |
| Threshold selected using validation only | 0.2 |

The original training file is deduplicated and checked against the fixed official test set, then split 80/20
stratified into fitting and policy validation. The vocabulary is fitted on the fitting partition only.
Neither the classifier hyperparameters nor threshold is tuned on the test set. One prespecified linear model
is compared with intent-name keyword overlap; this weak baseline is not a state-of-the-art competitor.

The threshold maximizes validation coverage subject to at least 75 routed examples and a Wilson lower bound ≥90%.
That validation bound is a selection heuristic, not a post-selection guarantee. Independent test results are reported
above; category-specific precision and domain shift can still fail. Scores are uncalibrated classifier probabilities,
not assurances of correctness. Blank/unknown-vocabulary input always goes to review. The seven handwritten
challenge prompts are smoke checks, not a validated out-of-domain detector.

Under illustrative costs of 1 unit per manual review and 8 per wrong route, modeled cost is
67.08 units per 100 queries versus 100 for manual-only. This assumes perfect manual
review and excludes infrastructure, retraining and delay; it is not measured financial savings.

Decision: a domain-expert-reviewed shadow pilot only. Do not send replies or take account actions automatically.
Audit per-intent errors, label drift, escalation outcomes and review workload before changing this boundary.

Source: [PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets), revision `57ec275d8078af65b7731c2a98be812d844a6d6b`,
CC BY 4.0. See `data/provenance.json`, `test_predictions.csv`, `per_intent.csv`, and `error_examples.json`.
