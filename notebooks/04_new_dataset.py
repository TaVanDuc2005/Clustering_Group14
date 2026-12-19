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
    import subprocess
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.datasets import load_iris

    def find_root():
        starts = [Path.cwd()]
        for start in starts:
            for folder in (start, *start.parents, start / "Clustering_Group14"):
                if (folder / "src" / "torque.py").is_file():
                    return folder.resolve()
        url = "https://github.com/TaVanDuc2005/Clustering_Group14.git"
        subprocess.run(["git", "clone", "--depth", "1", url], check=True)
        return Path("Clustering_Group14").resolve()

    ROOT = find_root()
    sys.path.insert(0, str(ROOT / "src"))

    import metrics
    import plots
    import torque
    import tracking

    return (
        KMeans,
        ROOT,
        csv,
        load_iris,
        metrics,
        mo,
        np,
        os,
        plots,
        torque,
        tracking,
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
        và Calinski–Harabasz. Ngoài cấu hình tự chọn số cụm, nhóm thử thêm
        trường hợp biết trước `K=3` và baseline K-means.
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
def _(KMeans, X, metrics, np, os, plots, tracking, torque, y):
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
        scores["noise_fraction"] = float(
            np.mean(result.labels_noise == torque.NOISE_LABEL)
        )

        known = torque.torque_clustering(
            X,
            n_clusters=3,
            candidate=candidate,
            cut_policy=cut_policy,
        )
        known_scores = metrics.evaluate(X, y, known.labels)

        kmeans_labels = KMeans(
            n_clusters=3,
            random_state=seed,
            n_init=10,
        ).fit_predict(X)
        kmeans_scores = metrics.evaluate(X, y, kmeans_labels)

        comparison_figure = plots.cluster_grid(
            [
                ("Iris – nhãn thật", X[:, :2], y),
                ("Iris – Torque tự chọn K", X[:, :2], result.labels),
                ("Iris – Torque biết K=3", X[:, :2], known.labels),
                ("Iris – K-means K=3", X[:, :2], kmeans_labels),
            ],
            ncols=2,
            panel=4,
        )

        run.log_evaluation(scores)
        run.log(
            {
                "known_k_acc": known_scores["acc"],
                "known_k_nmi": known_scores["nmi"],
                "known_k_ari": known_scores["ari"],
                "kmeans_acc": kmeans_scores["acc"],
                "kmeans_nmi": kmeans_scores["nmi"],
                "kmeans_ari": kmeans_scores["ari"],
            }
        )
        run.log_figure("clusters", comparison_figure)

    tau_sorted = np.sort(result.tree.tau)[::-1]
    top_torques = tau_sorted[:3].tolist()

    return (
        comparison_figure,
        kmeans_labels,
        kmeans_scores,
        known,
        known_scores,
        result,
        scores,
        top_torques,
    )


@app.cell
def _(
    ROOT,
    csv,
    kmeans_scores,
    known,
    known_scores,
    result,
    scores,
):
    output = ROOT / "results" / "04_new_dataset.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    common = {
        "dataset": "Iris",
        "source": "sklearn.datasets.load_iris",
        "n": 150,
        "d": 4,
        "k_true": 3,
        "candidate": "layer>=1",
        "cut_policy": "paper",
    }

    rows = [
        {
            **common,
            "variant": "torque_auto_k",
            "k_pred": result.n_clusters,
            "acc": scores.get("acc"),
            "nmi": scores.get("nmi"),
            "ari": scores.get("ari"),
            "silhouette": scores.get("silhouette"),
            "dbi": scores.get("dbi"),
            "ch": scores.get("ch"),
            "noise_fraction": scores.get("noise_fraction"),
        },
        {
            **common,
            "variant": "torque_known_k=3",
            "k_pred": known.n_clusters,
            "acc": known_scores.get("acc"),
            "nmi": known_scores.get("nmi"),
            "ari": known_scores.get("ari"),
            "silhouette": known_scores.get("silhouette"),
            "dbi": known_scores.get("dbi"),
            "ch": known_scores.get("ch"),
            "noise_fraction": float((known.labels_noise == -1).mean()),
        },
        {
            **common,
            "variant": "kmeans_k=3",
            "k_pred": 3,
            "candidate": None,
            "cut_policy": None,
            "acc": kmeans_scores.get("acc"),
            "nmi": kmeans_scores.get("nmi"),
            "ari": kmeans_scores.get("ari"),
            "silhouette": kmeans_scores.get("silhouette"),
            "dbi": kmeans_scores.get("dbi"),
            "ch": kmeans_scores.get("ch"),
            "noise_fraction": None,
        },
    ]

    fields = [
        "dataset", "source", "n", "d", "k_true", "variant", "k_pred",
        "candidate", "cut_policy", "acc", "nmi", "ari", "silhouette",
        "dbi", "ch", "noise_fraction",
    ]

    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    return output


@app.cell
def _(ROOT, comparison_figure):
    comparison_figure.savefig(
        ROOT / "figures" / "04_new_dataset.png",
        dpi=200,
    )
    comparison_figure
    return


@app.cell
def _(mo, result, scores, top_torques, known_scores, kmeans_scores):
    def fmt(value):
        return "–" if value is None else f"{value:.4f}"

    mo.md(
        f"""
        ## Phân tích kết quả

        - Số cụm thật: `3`.
        - Torque tự chọn số cụm: `K={result.n_clusters}`.
        - Torque với `K=3`: ACC `{fmt(known_scores["acc"])}`,
          NMI `{fmt(known_scores["nmi"])}`,
          ARI `{fmt(known_scores["ari"])}`.
        - K-means với `K=3`: ACC `{fmt(kmeans_scores["acc"])}`,
          NMI `{fmt(kmeans_scores["nmi"])}`,
          ARI `{fmt(kmeans_scores["ari"])}`.
        - Ba torque lớn nhất trong cây: `{[round(x, 4) for x in top_torques]}`.

        Torque tự chọn `K=2` vì khoảng cách torque lớn nhất tạo ra điểm cắt đầu
        tiên của TGap, tách nhóm *setosa* khỏi hai loài còn lại. Khi biết trước
        `K=3`, kết quả cải thiện rõ rệt, cho thấy hạn chế chính trên Iris nằm ở
        bước tự chọn số cụm hơn là ở cấu trúc cây gộp.

        Hình minh họa dùng hai thuộc tính đầu tiên của Iris, không phải phép
        chiếu PCA. Iris là dataset nhỏ và tương đối đơn giản; kết quả không đại
        diện cho dữ liệu lớn hoặc các cụm phi lồi.
        """
    )
    return


if __name__ == "__main__":
    app.run()
