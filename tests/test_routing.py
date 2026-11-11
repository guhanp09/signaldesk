import numpy as np
import pandas as pd
import pytest

from signaldesk.core import (
    explain,
    label_baseline,
    lower_bound,
    model,
    normalize,
    operating_metrics,
    route,
    select_threshold,
    split_data,
)


@pytest.fixture
def fitted():
    texts = ["bank card arrival", "card delivery tracking", "arrival of card", "new card delivery",
             "cash withdrawal atm", "cash from atm", "withdraw cash", "atm withdrawal issue",
             "change personal address", "update personal address", "change home address", "home address update"]
    labels = ["card"] * 4 + ["cash"] * 4 + ["address"] * 4
    return model().fit(texts, labels)


def test_unknown_and_blank_always_review(fitted):
    _, _, accepted = route(fitted, ["", "galactic zebras"], 0)
    assert not accepted.any()


def test_explanation_references_observed_features(fitted):
    terms = explain(fitted, "cash withdrawal atm")
    assert terms
    assert all(t["term"] in "cash withdrawal atm" for t in terms)


def test_review_all_fallback_when_validation_fails():
    probs = np.tile([.8, .2], (100, 1))
    threshold, curve = select_threshold(probs, ["a", "b"], ["b"] * 100)
    assert threshold > 1 and len(curve) > 10


def test_selects_coverage_subject_to_precision():
    probs = np.array([[.95, .05]] * 100 + [[.4, .6]] * 100)
    threshold, _ = select_threshold(probs, ["a", "b"], ["a"] * 200)
    assert .6 < threshold <= .95


def test_cost_reconciles_with_wrong_routes():
    m = operating_metrics(["a", "b", "a"], [.9, .9, .2], np.array([True, True, False]), ["a", "a", "b"])
    assert m["wrong_routes"] == 1 and m["reviewed"] == 1
    assert m["modeled_cost_per_100"] == pytest.approx(300)


def test_split_has_no_normalized_leakage():
    tr = pd.DataFrame([{"text": f"{label} message {i}", "category": label}
                       for label in ["card", "cash"] for i in range(20)])
    tr = pd.concat([tr, tr.iloc[:2]], ignore_index=True)
    te = pd.DataFrame([{"text": " CARD message 0 ", "category": "card"},
                       {"text": "new test query", "category": "cash"}])
    fit, val, test, sizes = split_data(tr, te)
    assert not set(fit.key) & set(val.key)
    assert not set(fit.key) & set(test.key)
    assert sizes["training_duplicates_removed"] == 2
    assert sizes["training_test_overlap_removed"] == 1


def test_conflicting_labels_fail():
    data = pd.DataFrame({"text": ["same", "SAME"], "category": ["a", "b"]})
    with pytest.raises(ValueError, match="Conflicting"):
        split_data(data, data)


def test_baseline_and_normalization():
    assert label_baseline(["my cash withdrawal"], ["card_arrival", "cash_withdrawal"])[0] == "cash_withdrawal"
    assert normalize(" A\n B ") == "a b"


def test_lower_bound_not_point_estimate():
    assert lower_bound(0, 0) == 0
    assert 0 < lower_bound(90, 100) < .9


def test_threshold_zero_routes_known_features(fitted):
    _, _, accepted = route(fitted, ["cash withdrawal"], 0)
    assert accepted[0]
