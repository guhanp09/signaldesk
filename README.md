# SignalDesk

Suggest a route for a banking support request and decide when a person should review it. The prototype covers 77 intents.

**[Compare routing policies](https://guhanp09.github.io/project-portfolio/signaldesk/)** · [Routing evaluation](reports/evaluation.md) · [Run from source](#run)

[![SignalDesk walkthrough displaying accepted precision, coverage and review workload](https://guhanp09.github.io/project-portfolio/assets/previews/signaldesk.png)](https://guhanp09.github.io/project-portfolio/signaldesk/)

## Start with this decision

Switch from routing every query to using the review cutoff. On 3,080 held-out queries, the cutoff removed 150 wrong suggestions and sent 282 cases to review. The 223 wrong accepted routes informed the recommendation for a shadow pilot.

<details>
<summary>Project chronology</summary>

Original project work ran from May to October 2024. I created this GitHub repository for the portfolio edition on 11 November 2026. The classifier, routing threshold and benchmark below describe that edition.

</details>

## Measured benchmark results

| Held-out measure | Result |
|---|---:|
| Official test queries / intents | 3,080 / 77 |
| Intent-name keyword baseline accuracy | 31.46% |
| Learned model accuracy / macro F1 | 87.89% / 0.8791 |
| Coverage at validation-selected threshold | 90.84% |
| Precision on accepted queries | 92.03% |
| Lower bound of 95% precision interval | 90.97% |
| Wrong accepted routes | 223 |

These are public-benchmark results, **not customer deployment metrics**. The baseline is deliberately inexpensive,
not a claim of competition with current state-of-the-art models. The 223 wrong routes are part of the product decision.
See the [evaluation](reports/evaluation.md), [every test prediction](reports/test_predictions.csv),
[category breakdown](reports/per_intent.csv) and [failure examples](reports/error_examples.json).

## Run

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]' -c constraints.txt
python -m signaldesk evaluate
python -m signaldesk route --text 'My card has not arrived yet'
pytest -q
```

The first evaluation downloads two public CSVs from a pinned source commit, trains locally and writes `models/router.joblib`.
No paid provider or API key is required. Only load model artifacts you generated or trust; joblib files can execute code.
Open `reports/tradeoff.html` for an offline interactive report.

## Evaluation design

- Preserve the 3,080-row official test set. Remove four normalized duplicates and seven test overlaps from training.
- Split the remaining 9,992 training examples into 7,993 fitting and 1,999 validation examples.
- Fit vocabulary and model only on the fitting partition. Select the routing threshold only on validation.
- Record per-intent coverage, errors, sparse feature contributions and a hypothetical review-cost sensitivity.
- Send blank or unknown-vocabulary inputs to review. Explicitly retain challenge failures.

## Why the default is a reviewed pilot

A threshold that looks good in-domain is not an out-of-domain detector. A handwritten instruction-like prompt was
accepted by the classifier. Another accepted challenge, 'please delete my account', is a legitimate in-domain intent
but must never trigger an automatic account action. These observations reinforce the boundary: suggestions for a
reviewer, not autonomous support. Scores are uncalibrated; language and business-domain drift are untested.

[Product brief](docs/product-brief.md) · [Model and decision notes](docs/decisions.md) · [Validation](docs/validation.json)

## Data attribution

BANKING77 was released by [PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets), under **CC BY 4.0**.
Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*.
[Paper](https://arxiv.org/abs/2003.04807). Source revision and downloaded-file hashes are in
[data/provenance.json](data/provenance.json). Raw CSVs and locally trained models are excluded from Git.
Public excerpts retain this attribution. Project source uses the MIT license.
