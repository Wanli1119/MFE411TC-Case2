"""Reproduce the Case 2 screening experiment using an authorised local CSV."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
REVIEW_FRACTION = 0.25
DISC_COUNTS = (14, 15, 16, 17)  # Zero-based indices among predictors, F15 to F18.


def split_rows(labels):
    """Set aside test rows and split the remainder into training and validation."""
    development, test = train_test_split(
        np.arange(len(labels)), test_size=0.20, stratify=labels, random_state=SEED
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=labels[development], random_state=SEED
    )
    return train, validation, test


def count_training_matches(rows, train, test):
    """Count test rows also found verbatim in training, including the label."""
    training_rows = {tuple(row) for row in rows[train]}
    return sum(tuple(row) in training_rows for row in rows[test])


def fit_model(inputs, labels):
    """Use training data alone to drop constants, scale inputs and learn weights."""
    return make_pipeline(
        VarianceThreshold(),
        StandardScaler(),
        LogisticRegression(C=1, max_iter=3000, random_state=SEED),
    ).fit(inputs, labels)


def count_flags(labels, selected):
    """Compare a review list against the original course labels."""
    found = int(labels[selected].sum())
    positives = int(labels.sum())
    return {
        "reviewed": int(len(selected)),
        "positives": positives,
        "found": found,
        "missed": positives - found,
        "other_flags": int(len(selected)) - found,
    }


def top_for_review(scores, budget):
    """Break any score ties with a seeded shuffle independent of the labels."""
    tie_order = np.random.default_rng(SEED).permutation(len(scores))
    return tie_order[np.argsort(-scores[tie_order], kind="stable")][:budget]


def evaluate(labels, scores, budget):
    """Report ranking quality and two different ways to make a review list."""
    return {
        "AP": float(average_precision_score(labels, scores)),
        "fixed_budget": count_flags(labels, top_for_review(scores, budget)),
        "fixed_cutoff": count_flags(labels, np.flatnonzero(scores >= 0.50)),
    }


def describe_split(labels, indices):
    """Return only aggregate counts for the chosen subset."""
    return {"rows": len(indices), "positives": int(labels[indices].sum())}


def analyse(raw):
    """Compare input sets while holding the method and review budget fixed."""
    rows = list(csv.reader(raw.decode("utf-8-sig").splitlines()))
    values = np.asarray(rows[1:], dtype=float)
    if values.ndim != 2 or values.shape[1] != 24 or rows[0][0] != "Y":
        raise ValueError("Expected the authorised Case 2 CSV with Y and 23 inputs")
    if not np.isfinite(values).all() or set(np.unique(values[:, 0])) != {0, 1}:
        raise ValueError("Expected finite measurements and both labels 0 and 1")
    # Keep the first copy of each complete row and preserve relative file order.
    _, first = np.unique(values, axis=0, return_index=True)
    clean = values[np.sort(first)]
    y = clean[:, 0].astype(int)
    x = clean[:, 1:]
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Conflicting labels for identical inputs require review")

    train, validation, test = split_rows(y)
    raw_train, _, raw_test = split_rows(values[:, 0].astype(int))
    boundary = int(0.80 * len(y))
    before = np.arange(boundary)
    after = np.arange(boundary, len(y))
    groups = {
        "all": list(range(x.shape[1])),
        "counts_only": list(DISC_COUNTS),
        "without_counts": [i for i in range(x.shape[1]) if i not in DISC_COUNTS],
    }
    random_results = {}
    order_results = {}
    validation_ap = {}
    weights = []
    for name, columns in groups.items():
        inputs = x[:, columns]
        model = fit_model(inputs[train], y[train])
        scores = model.predict_proba(inputs[test])[:, 1]
        random_results[name] = evaluate(y[test], scores, int(len(test) * REVIEW_FRACTION))
        validation_scores = model.predict_proba(inputs[validation])[:, 1]
        validation_ap[name] = float(average_precision_score(y[validation], validation_scores))

        ordered_model = fit_model(inputs[before], y[before])
        ordered_scores = ordered_model.predict_proba(inputs[after])[:, 1]
        order_results[name] = evaluate(y[after], ordered_scores, int(len(after) * REVIEW_FRACTION))

        if name == "all":
            active = np.asarray(columns)[model.named_steps["variancethreshold"].get_support()]
            coefficients = model.named_steps["logisticregression"].coef_[0]
            weights = [
                {"feature": f"F{idx + 1:02d}", "weight": float(coef)}
                for idx, coef in zip(active, coefficients)
            ]
            weights.sort(key=lambda item: -abs(item["weight"]))

    tests = {"random": random_results, "file_order": order_results}
    baselines = {}
    for name, idx in (("random", test), ("file_order", after)):
        share = float(y[idx].mean())
        # With no score differences, uniformly sampling a quarter gives this expected count.
        baselines[name] = {
            "constant_score_AP": share,
            "expected_found_if_random": int(len(idx) * REVIEW_FRACTION) * share,
        }

    return {
        "data": {
            "raw_rows": len(values),
            "clean_rows": len(clean),
            "duplicates_removed": len(values) - len(clean),
            "raw_positives": int(values[:, 0].sum()),
            "clean_positives": int(y.sum()),
            "raw_row_fifths_positive_share": [float(part.mean()) for part in np.array_split(values[:, 0], 5)],
            "raw_test_rows": len(raw_test),
            "matches_before": count_training_matches(values, raw_train, raw_test),
            "matches_after": count_training_matches(clean, train, test),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        "split": {
            name: describe_split(y, idx)
            for name, idx in (("train", train), ("validation", validation), ("test", test),
                              ("file_order_train", before), ("file_order_test", after))
        },
        "tests": tests,
        "baseline": baselines,
        "validation_AP": validation_ap,
        "standardized_coefficients": weights,
        "seed": SEED,
        "budget_fraction": REVIEW_FRACTION,
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }


def save_results(result, out):
    """Save aggregate metrics and a compact table for reproducing the report."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out / "model_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        metrics = ("reviewed", "positives", "found", "missed", "other_flags")
        table = csv.DictWriter(file, fieldnames=["test", "inputs", "rule", "AP", *metrics])
        table.writeheader()
        for test, groups in result["tests"].items():
            for inputs, scores in groups.items():
                for rule in ("fixed_budget", "fixed_cutoff"):
                    table.writerow(dict(test=test, inputs=inputs, rule=rule, AP=scores["AP"], **scores[rule]))


def main():
    """Read a local case file and write repeatable analysis results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyse(args.input.read_bytes())
    save_results(result, args.output)
    # Keep the IDE console concise and easy to check against the report.
    labels = {"all": "All fields", "counts_only": "Disc counts only",
              "without_counts": "Without disc counts"}
    print(f"Case 2: {result['data']['clean_rows']:,} distinct records")
    for test, title in (("random", "Random test"), ("file_order", "Final rows")):
        print(title)
        for name, evaluation in result["tests"][test].items():
            counts = evaluation["fixed_budget"]
            print(f"  {labels[name]}: found {counts['found']} of {counts['positives']} "
                  f"labels of 1 in {counts['reviewed']} reviews")
    print(f"Results saved to {args.output / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()
