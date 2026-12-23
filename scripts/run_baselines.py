
"""T07: Baseline comparison using shared project metrics.

Run from repository root:
    python scripts/run_baselines.py \
        --datasets flame unbalanced atom zoo \
        --output results/baselines.csv

Methods:
    - KMeans
    - HAC-average
    - HAC-single
    - HDBSCAN (scikit-learn)

KMeans and HAC use the ground-truth number of clusters.
HDBSCAN does not receive K.

External metrics are computed through src/metrics.py:
    - ACC: Hungarian matching
    - NMI: geometric average
    - ARI

Noise protocol:
    HDBSCAN noise label (-1) is retained as a predicted cluster
    when computing external metrics. This keeps all samples in
    the evaluation and uses the same shared metric implementation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import (
    AgglomerativeClustering,
    HDBSCAN,
    KMeans,
)
from sklearn.preprocessing import normalize


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_dataset
from metrics import external_scores


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------


def evaluate(labels, y):
    """Evaluate predicted labels using the project's shared metrics."""

    labels = np.asarray(labels)
    y = np.asarray(y)

    # Số cụm thực tế, không tính noise (-1).
    valid = labels != -1
    k_pred = int(np.unique(labels[valid]).size)

    # Tính metric bằng hàm dùng chung của project.
    scores = external_scores(
        y_true=y,
        y_pred=labels,
        noise_label=-1,
        exclude_noise=False,
    )

    return {
        "k_pred": k_pred,
        "noise_fraction": float(np.mean(~valid)),
        "n_evaluated": len(y),
        "nmi": scores["nmi"],
        "ari": scores["ari"],
        "acc_hungarian": scores["acc"],
    }



# ---------------------------------------------------------------------
# Clustering methods
# ---------------------------------------------------------------------

def run_kmeans(X, k, seed):
    model = KMeans(
        n_clusters=k,
        n_init=20,
        random_state=seed,
    )
    return model.fit_predict(X)


def run_hac(X, k, metric, linkage):
    model = AgglomerativeClustering(
        n_clusters=k,
        linkage=linkage,
        metric=metric,
    )
    return model.fit_predict(X)


def run_hdbscan(X, metric, min_cluster_size):
    model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric=metric,
        algorithm="auto",
    )
    return model.fit_predict(X)


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def run_experiment(dataset_name, seed=0):
    """Run all baseline methods on one dataset."""

    print(f"\n{'=' * 65}")
    print(f"Dataset: {dataset_name}")
    print(f"{'=' * 65}")

    ds = load_dataset(dataset_name)

    X = np.asarray(ds.X, dtype=float)
    y = ds.y

    if y is None:
        print(f"Skip {dataset_name}: ground-truth labels unavailable.")
        return []

    y = np.asarray(y)
    k = int(ds.n_clusters)

    # Match the dataset's distance metric.
    if ds.metric == "cosine":
        X = normalize(X)
        metric = "cosine"
    else:
        metric = "euclidean"

    print(f"Samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Ground-truth K: {k}")
    print(f"Metric: {metric}")

    methods = []

    # KMeans
    methods.append(
        (
            "KMeans",
            run_kmeans(X, k, seed),
        )
    )

    # HAC-average
    methods.append(
        (
            "HAC-average",
            run_hac(X, k, metric, "average"),
        )
    )

    # HAC-single
    methods.append(
        (
            "HAC-single",
            run_hac(X, k, metric, "single"),
        )
    )

    # HDBSCAN
    min_cluster_size = max(5, int(0.02 * len(X)))

    try:
        hdbscan_labels = run_hdbscan(
            X,
            metric,
            min_cluster_size,
        )

        methods.append(("HDBSCAN", hdbscan_labels))

    except (ValueError, TypeError) as exc:
        print(
            f"Warning: HDBSCAN skipped on {dataset_name}: {exc}"
        )

    # Evaluate all methods
    rows = []

    for method_name, labels in methods:
        scores = evaluate(labels, y)

        row = {
            "dataset": dataset_name,
            "method": method_name,
            "metric": metric,
            "k_true": k,
            **scores,
        }

        rows.append(row)

        print(
            f"{method_name:15s} "
            f"NMI={scores['nmi']:.4f} "
            f"ARI={scores['ari']:.4f} "
            f"ACC={scores['acc_hungarian']:.4f} "
            f"K={scores['k_pred']}"
        )

    return rows


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run clustering baseline experiments."
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["flame", "unbalanced", "atom", "zoo"],
        help="Dataset names.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results/baselines.csv",
        help="Output CSV path.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for KMeans.",
    )

    args = parser.parse_args(argv)

    all_rows = []

    for dataset_name in args.datasets:
        rows = run_experiment(
            dataset_name=dataset_name,
            seed=args.seed,
        )
        all_rows.extend(rows)

    if not all_rows:
        print("\nNo results were generated.")
        return

    results = pd.DataFrame(all_rows)

    output_path = Path(args.output)

    if not output_path.is_absolute():
        output_path = ROOT / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("BASELINE RESULTS")
    print("=" * 65)

    print(
        results[
            [
                "dataset",
                "method",
                "k_true",
                "k_pred",
                "nmi",
                "ari",
                "acc_hungarian",
                "noise_fraction",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
