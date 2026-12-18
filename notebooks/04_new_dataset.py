# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "numpy", "scipy", "scikit-learn", "matplotlib", "wandb"]
# ///
"""T06: Đánh giá Torque Clustering trên dataset Iris ngoài bài báo."""

from __future__ import annotations

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    import os
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    from sklearn.datasets import load_iris

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src"))

    import metrics
    import plots
    import torque
    import tracking

    return (
        ROOT, csv, load_iris, metrics, mo, np, os,
        plots, torque, tracking,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # T06 – Dataset mới: Iris

        Iris không nằm trong các dataset của bài báo. Bộ dữ liệu gồm 150 mẫu,
        4 thuộc tính và 3 lớp. Thí nghiệm dùng cấu hình chính của nhóm:
        `candidate="layer>=1"` và `cut_policy="paper"`.

        Kết quả được đánh giá bằng ACC, NMI, ARI, Silhouette, Davies–Bouldin
        và Calinski–Harabasz.
        """
    )
    return


@app.cell
def _(load_iris, np):
    iris = load_iris()
    X = np.asarray(iris.data, dtype=float)
    y = np.asarray(iris.target, dtype=int)
    return X, y


@app.cell
def _(X, metrics, os, tracking, torque, y):
    candidate = "layer>=1"
    cut_policy = "paper"
    seed = 0
    mode = os.environ.get("WANDB_MODE", "disabled")

    with tracking.init_run(
        notebook="04_new_dataset",
        dataset="iris",
        method="torque",
        seed=seed,
        params={
            "candidate": candidate,
            "cut_policy": cut_policy,
            "metric": "euclidean",
        },
        mode=mode,
    ) as run:
        result = torque.torque_clustering(
            X,
            candidate=candidate,
            cut_policy=cut_policy,
        )
        scores = metrics.evaluate(X, y, result.labels)
        scores["n_clusters_pred"] = result.n_clusters
        run.log_evaluation(scores)

    return result, scores


@app.cell
def _(ROOT, csv, result, scores, y):
    output = ROOT / "results" / "04_new_dataset.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "dataset": "Iris",
        "source": "sklearn.datasets.load_iris",
        "n": 150,
        "d": 4,
        "k_true": 3,
        "k_pred": result.n_clusters,
        "candidate": "layer>=1",
        "cut_policy": "paper",
        "acc": scores.get("acc"),
        "nmi": scores.get("nmi"),
        "ari": scores.get("ari"),
        "silhouette": scores.get("silhouette"),
        "dbi": scores.get("dbi"),
        "ch": scores.get("ch"),
        "noise_fraction": float((result.labels_noise == -1).mean()),
    }

    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)

    return output


@app.cell
def _(ROOT, X, plots, result):
    labels = result.labels_noise
    figure = plots.cluster_grid(
        [("Iris – Torque Clustering", X[:, :2], labels)],
        panel=5,
    )
    figure.savefig(ROOT / "figures" / "04_new_dataset.png", dpi=200)
    figure
    return figure


@app.cell
def _(mo, result, scores):
    def fmt(value):
        return "–" if value is None else f"{value:.4f}"

    mo.md(
        f"""
        ## Kết quả

        - Số cụm thật: `3`
        - Số cụm tìm được: `{result.n_clusters}`
        - ACC: `{fmt(scores.get("acc"))}`
        - NMI: `{fmt(scores.get("nmi"))}`
        - ARI: `{fmt(scores.get("ari"))}`
        - Silhouette: `{fmt(scores.get("silhouette"))}`
        - DBI: `{fmt(scores.get("dbi"))}`
        - CH: `{fmt(scores.get("ch"))}`

        Hình minh họa sử dụng hai thuộc tính đầu tiên của Iris, không phải phép chiếu PCA.

        Iris là dataset nhỏ và tương đối đơn giản; kết quả không đại diện cho
        khả năng xử lý dữ liệu lớn hoặc các cụm phi lồi.
        """
    )
    return


if __name__ == "__main__":
    app.run()
