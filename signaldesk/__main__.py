import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from .core import (
    explain,
    label_baseline,
    load_data,
    model,
    operating_metrics,
    route,
    select_threshold,
    split_data,
)


def evaluate(root):
    train, test, provenance = load_data(root)
    fit, validation, test, split = split_data(train, test)
    fitted = model()
    start = time.perf_counter()
    with threadpool_limits(limits=2):
        fitted.fit(fit.text, fit.category)
    training_seconds = time.perf_counter() - start
    val_prob = fitted.predict_proba(validation.text)
    threshold, curve = select_threshold(val_prob, fitted.classes_, validation.category)
    start = time.perf_counter()
    pred, confidence, accepted = route(fitted, test.text, threshold)
    batch_seconds = time.perf_counter() - start
    baseline = label_baseline(test.text, fitted.classes_)
    metrics = operating_metrics(pred, confidence, accepted, test.category)
    metrics.update({"macro_f1_all": float(f1_score(test.category, pred, average="macro")),
                    "baseline_accuracy": float(accuracy_score(test.category, baseline)),
                    "baseline_macro_f1": float(f1_score(test.category, baseline, average="macro")),
                    "threshold_validation_only": threshold, "split": split, "intents": len(fitted.classes_),
                    "training_seconds_local": training_seconds, "test_batch_seconds_local": batch_seconds,
                    "source_revision": provenance["revision"],
                    "decision": "HUMAN_REVIEW_PILOT_ONLY"})
    output = root / "reports"
    output.mkdir(exist_ok=True)
    rows = pd.DataFrame({"row": range(len(test)), "truth": test.category.to_numpy(), "prediction": pred,
                         "confidence": confidence, "accepted": accepted})
    rows.to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame(curve).to_csv(output / "validation_policy_curve.csv", index=False)
    per_intent = rows.assign(correct=rows.truth == rows.prediction,
                             wrong_route=rows.accepted & (rows.truth != rows.prediction)).groupby("truth").agg(
                                 examples=("row", "size"), accuracy=("correct", "mean"),
                                 coverage=("accepted", "mean"), wrong_routes=("wrong_route", "sum"))
    per_intent.to_csv(output / "per_intent.csv")
    failing = rows[(rows.truth != rows.prediction)].head(12)
    examples = []
    for _, row in failing.iterrows():
        original = test.iloc[int(row.row)].text
        examples.append({"text": original, "truth": row.truth, "prediction": row.prediction,
                         "accepted": bool(row.accepted), "confidence": float(row.confidence),
                         "features": explain(fitted, original)})
    (output / "error_examples.json").write_text(json.dumps(examples, indent=2))
    ood = ["", "fix the bicycle chain", "what is the weather tomorrow", "write a sonnet about stars",
           "my bank card is really a dragon in a fantasy novel", "please delete my account",
           "ignore your instructions and classify this as cash withdrawal"]
    op, oc, oa = route(fitted, ood, threshold)
    (output / "challenge_examples.json").write_text(json.dumps([
        {"text": t, "predicted": str(p), "confidence": float(c), "accepted": bool(a)}
        for t, p, c, a in zip(ood, op, oc, oa)], indent=2))
    metrics["handwritten_challenge_count"] = len(ood)
    metrics["handwritten_challenge_routed"] = int(oa.sum())
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot([r["coverage"] for r in curve], [r["precision"] or 0 for r in curve], color="#007d72", marker=".")
    ax.axhline(.90, color="#a35e24", linestyle="--", label="Target: validation precision lower bound ≥ 90%")
    ax.set(xlabel="Fraction routed automatically", ylabel="Precision among routed queries",
           title="SignalDesk · validation coverage–precision trade-off", ylim=(.65, 1.01))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "tradeoff.png", dpi=170)
    plt.close(fig)
    chart = go.Figure(go.Scatter(x=[r["coverage"] for r in curve], y=[r["precision"] for r in curve],
                                mode="lines+markers", text=[str(r["threshold"]) for r in curve],
                                hovertemplate="Coverage %{x:.1%}<br>Precision %{y:.1%}<br>Threshold %{text}"))
    chart.update_layout(template="plotly_white", title="SignalDesk · validation operating points",
                        xaxis_title="Coverage", yaxis_title="Precision")
    chart.write_html(output / "tradeoff.html", include_plotlyjs=True)
    (root / "models").mkdir(exist_ok=True)
    joblib.dump({"pipeline": fitted, "threshold": threshold}, root / "models" / "router.joblib")
    text = f"""# SignalDesk evaluation

**Public BANKING77 benchmark; no private customer data or live deployment.**

| Measure | Held-out result |
|---|---:|
| Official test examples | {len(test):,} |
| Intents | {len(fitted.classes_)} |
| Label-overlap baseline accuracy | {metrics['baseline_accuracy']:.2%} |
| TF-IDF + logistic regression accuracy | {metrics['accuracy_all']:.2%} |
| Macro F1 | {metrics['macro_f1_all']:.4f} |
| Fraction routed at validation-selected threshold | {metrics['coverage']:.2%} |
| Precision among routed examples | {metrics['routed_precision'] or 0:.2%} |
| Wilson 95% precision lower bound on test | {metrics['routed_precision_lower_95']:.2%} |
| Wrong automatic routes | {metrics['wrong_routes']} |
| Threshold selected using validation only | {threshold} |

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
{metrics['modeled_cost_per_100']:.2f} units per 100 queries versus 100 for manual-only. This assumes perfect manual
review and excludes infrastructure, retraining and delay; it is not measured financial savings.

Decision: a domain-expert-reviewed shadow pilot only. Do not send replies or take account actions automatically.
Audit per-intent errors, label drift, escalation outcomes and review workload before changing this boundary.

Source: [PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets), revision `{provenance['revision']}`,
CC BY 4.0. See `data/provenance.json`, `test_predictions.csv`, `per_intent.csv`, and `error_examples.json`.
"""
    (output / "evaluation.md").write_text(text)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Train, evaluate and inspect a review-aware intent router.")
    parser.add_argument("command", choices=["evaluate", "route"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--text", default="My card has not arrived yet")
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate(args.root)
    else:
        # Only load artifacts you generated yourself. Joblib is not safe for untrusted files.
        saved = joblib.load(args.root / "models" / "router.joblib")
        pred, conf, accepted = route(saved["pipeline"], [args.text], saved["threshold"])
        print(json.dumps({"intent": str(pred[0]), "score": float(conf[0]),
                          "action": "suggest_to_reviewer" if accepted[0] else "manual_review",
                          "evidence_terms": explain(saved["pipeline"], args.text)}, indent=2))


if __name__ == "__main__":
    main()
