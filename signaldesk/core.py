import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SOURCE_REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"
SOURCE_BASE = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{SOURCE_REVISION}"
SOURCE_HASHES = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}


def normalize(text):
    return re.sub(r"\s+", " ", str(text).strip().casefold())


def load_data(root):
    root = Path(root)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ["train.csv", "test.csv"]:
        path = raw / name
        url = f"{SOURCE_BASE}/banking_data/{name}"
        if not path.exists():
            with urlopen(url, timeout=60) as response:
                content = response.read(4_000_000)
            path.write_bytes(content)
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != SOURCE_HASHES[name]:
            raise ValueError(f"Source checksum mismatch for {name}; remove the cached file and retry.")
        records.append({"file": name, "url": url, "sha256": hashlib.sha256(content).hexdigest(),
                        "bytes": len(content)})
    provenance = {"dataset": "BANKING77", "owner": "PolyAI", "license": "CC-BY-4.0",
                  "revision": SOURCE_REVISION, "files": records,
                  "citation": "Casanueva et al. (2020), Efficient Intent Detection with Dual Sentence Encoders",
                  "paper": "https://arxiv.org/abs/2003.04807"}
    (root / "data" / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return pd.read_csv(raw / "train.csv"), pd.read_csv(raw / "test.csv"), provenance


def split_data(train, test, seed=41):
    """Keep official test fixed; remove duplicate utterances before stratified split."""
    for frame in [train, test]:
        if not {"text", "category"} <= set(frame.columns) or frame[["text", "category"]].isna().any().any():
            raise ValueError("Expected non-null text and category columns.")
    tr, te = train.copy(), test.copy()
    tr["key"], te["key"] = tr.text.map(normalize), te.text.map(normalize)
    if (tr.groupby("key").category.nunique() > 1).any():
        raise ValueError("Conflicting training labels for identical normalized utterances.")
    before = len(tr)
    tr = tr.drop_duplicates("key")
    duplicates = before - len(tr)
    overlap = tr.key.isin(set(te.key))
    removed_overlap = int(overlap.sum())
    tr = tr[~overlap].copy()
    fit, validation = train_test_split(tr, test_size=.20, random_state=seed, stratify=tr.category)
    assert not set(fit.key) & set(validation.key)
    assert not set(fit.key) & set(te.key)
    return fit, validation, te, {"official_training": before, "training_duplicates_removed": duplicates,
                                "training_test_overlap_removed": removed_overlap, "fit": len(fit),
                                "validation": len(validation), "test": len(te)}


def model():
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                               max_features=45000, strip_accents="unicode")),
                     ("classifier", LogisticRegression(C=4.0, max_iter=400, random_state=41))])


def label_baseline(texts, labels):
    """No-training baseline: overlap with readable intent names, deterministic tie break."""
    vocabulary = [set(label.replace("_", " ").split()) for label in labels]
    result = []
    for text in texts:
        tokens = set(re.findall(r"[a-z]+", str(text).lower()))
        scores = [len(tokens & words) / max(1, len(words)) for words in vocabulary]
        result.append(labels[int(np.argmax(scores))])
    return np.asarray(result)


def lower_bound(correct, n):
    if n == 0:
        return 0.0
    z = norm.ppf(.975)
    p = correct / n
    return float((p + z*z/(2*n) - z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1+z*z/n))


def select_threshold(probabilities, labels, truth, min_precision=.90, min_count=75):
    """Choose on validation only; test does not affect this operating point."""
    confidence = probabilities.max(axis=1)
    predicted = np.asarray(labels)[probabilities.argmax(axis=1)]
    curve, eligible = [], []
    for threshold in np.arange(.20, .951, .025):
        accepted = confidence >= threshold
        n = int(accepted.sum())
        correct = int((predicted[accepted] == np.asarray(truth)[accepted]).sum())
        row = {"threshold": float(round(threshold, 3)), "accepted": n,
               "coverage": n / len(truth), "precision": correct / n if n else None,
               "precision_lower_95": lower_bound(correct, n)}
        curve.append(row)
        if n >= min_count and row["precision_lower_95"] >= min_precision:
            eligible.append(row)
    chosen = max(eligible, key=lambda x: (x["coverage"], x["threshold"])) if eligible else None
    return chosen["threshold"] if chosen else 1.1, curve


def route(model_, texts, threshold):
    texts = list(texts)
    vectorizer, classifier = model_["tfidf"], model_["classifier"]
    vectors = vectorizer.transform(texts)
    probabilities = classifier.predict_proba(vectors)
    predictions = classifier.classes_[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    has_known_features = vectors.getnnz(axis=1) > 0
    accepted = (confidence >= threshold) & has_known_features
    return predictions, confidence, accepted


def explain(model_, text, limit=7):
    vector = model_["tfidf"].transform([text])
    classifier = model_["classifier"]
    probabilities = classifier.predict_proba(vector)[0]
    idx = int(probabilities.argmax())
    # The released model is multiclass. Handle binary fixture models explicitly too.
    coefficient = classifier.coef_[idx] if classifier.coef_.shape[0] > 1 else classifier.coef_[0] * (1 if idx else -1)
    values = vector.toarray()[0] * coefficient
    names = model_["tfidf"].get_feature_names_out()
    positions = np.argsort(values)[::-1]
    return [{"term": str(names[i]), "logit_contribution": float(values[i])}
            for i in positions if values[i] > 0][:limit]


def operating_metrics(predicted, confidence, accepted, truth, wrong_cost=8.0, review_cost=1.0):
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    n, routed = len(truth), int(accepted.sum())
    correct = int((predicted[accepted] == truth[accepted]).sum())
    mistakes = routed - correct
    return {"rows": n, "accuracy_all": float((predicted == truth).mean()),
            "routed": routed, "reviewed": n - routed, "coverage": routed/n,
            "routed_precision": correct/routed if routed else None,
            "routed_precision_lower_95": lower_bound(correct, routed),
            "wrong_routes": mistakes,
            "modeled_cost_per_100": 100 * (mistakes * wrong_cost + (n-routed)*review_cost) / n,
            "assumed_wrong_route_cost": wrong_cost, "assumed_review_cost": review_cost,
            "confidence_mean": float(np.mean(confidence))}
