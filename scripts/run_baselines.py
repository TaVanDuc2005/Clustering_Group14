"""T07: sklearn baselines for the same labeled datasets as Torque Clustering.

Run from repository root:
    python scripts/run_baselines.py --datasets flame unbalanced atom zoo --output results/baselines.csv

The script downloads source datasets via src/data.py and evaluates KMeans, HAC-average,
HAC-single and (when installed) HDBSCAN. K is set to the dataset ground-truth K for
KMeans/HAC so this is a controlled reference, not a fully automatic comparison.
For HDBSCAN, no K is supplied; it is an optional package.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics import confusion_matrix
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load_dataset


def evaluate(labels, y):
    labels = np.asarray(labels)
    y = np.asarray(y)

    valid = labels >= 0
    yv = y[valid]
    lv = labels[valid]

    # ACC trên các điểm được phân cụm
    if len(yv) > 0:
        _, yi = np.unique(yv, return_inverse=True)
        _, li = np.unique(lv, return_inverse=True)

        cm = confusion_matrix(yi, li)
        ri, ci = linear_sum_assignment(-cm)

        # ACC trên toàn bộ dữ liệu:
        # điểm noise được tính là dự đoán sai.
        acc = float(cm[ri, ci].sum() / len(y))
    else:
        acc = 0.0

    return {
        "k_pred": int(np.unique(lv).size),
        "noise_fraction": float(np.mean(~valid)),
        "nmi": float(normalized_mutual_info_score(y, labels)),
        "ari": float(adjusted_rand_score(y, labels)),
        "acc_hungarian": acc,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["flame","unbalanced","atom","zoo"])
    ap.add_argument("--output", default="results/baselines.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = []
    for name in args.datasets:
        ds = load_dataset(name)
        X = ds.X.astype(float)
        if ds.metric == "cosine":
            X = normalize(X)
            metric = "cosine"
        else:
            metric = "euclidean"
        y = ds.y
        if y is None:
            print(f"skip {name}: no labels")
            continue
        k = ds.n_clusters
        methods = [
            ("KMeans", KMeans(n_clusters=k, n_init=20, random_state=args.seed).fit_predict(X)),
            ("HAC-average", AgglomerativeClustering(n_clusters=k, linkage="average", metric=metric).fit_predict(X)),
            ("HAC-single", AgglomerativeClustering(n_clusters=k, linkage="single", metric=metric).fit_predict(X)),
        ]
        try:
            import hdbscan
            hlabels = hdbscan.HDBSCAN(
                metric=metric,
                algorithm="generic" if metric == "cosine" else "best",
                min_cluster_size=max(5, int(0.02 * len(X)))
            ).fit_predict(X)
            methods.append(("HDBSCAN", hlabels))
        except ImportError:
            pass
        for method, labels in methods:
            row = {"dataset": name, "method": method, "metric": metric, "k_true": k}
            row.update(evaluate(labels, y))
            rows.append(row)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nSaved: {out}")
if __name__ == "__main__":
    main()
