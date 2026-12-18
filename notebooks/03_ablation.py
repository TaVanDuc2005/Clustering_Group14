# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "numpy", "scipy", "scikit-learn", "matplotlib", "wandb"]
# ///
"""T05: Ablation study cho Torque Clustering."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np

    return mo, np


@app.cell
def _():
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src"))

    import data
    import metrics
    import plots
    import torque
    import tracking

    return ROOT, data, metrics, plots, torque, tracking


@app.cell
def _(mo):
    mo.md(
        """
        # T05 – Ablation study

        So sánh ảnh hưởng của điều kiện khối lượng và chính sách cắt cạnh.

        Tất cả biến thể dùng cùng dataset, cùng khoảng cách và cùng cấu hình
        đánh giá. Kết quả không dùng để chọn riêng cấu hình tốt nhất cho từng
        dataset.
        """
    )
    return


@app.cell
def _():
    import os

    CANDIDATE = "layer>=1"
    SEED = 0
    WANDB_MODE = os.environ.get("WANDB_MODE", "disabled")

    VARIANTS = [
        ("baseline", True, "paper"),
        ("no_mass_rule", False, "paper"),
        ("p7a", True, "p7a"),
        ("p7b", True, "p7b"),
    ]

    DATASET_NAMES = [
        "flame",
        "unbalanced",
        "multi_objective_3",
        "noisy",
    ]

    return CANDIDATE, DATASET_NAMES, SEED, VARIANTS, WANDB_MODE


@app.cell
def _(DATASET_NAMES, data):
    datasets = [data.load_dataset(name) for name in DATASET_NAMES]
    return datasets


@app.cell
def _(
    CANDIDATE,
    DATASET_NAMES,
    ROOT,
    SEED,
    VARIANTS,
    WANDB_MODE,
    data,
    datasets,
    metrics,
    np,
    torque,
    tracking,
):
    rows = []
    panel_items = []

    for ds in datasets:
        dist = data.distance_matrix(ds)

        for variant_name, mass_rule, cut_policy in VARIANTS:
            params = {
                "candidate": CANDIDATE,
                "mass_rule": mass_rule,
                "cut_policy": cut_policy,
                "metric": ds.metric,
            }

            with tracking.init_run(
                notebook="03_ablation",
                dataset=ds.name,
                method=variant_name,
                seed=SEED,
                params=params,
                mode=WANDB_MODE,
                local_dir=str(ROOT / "results" / "runs"),
            ) as run:
                result = torque.torque_clustering(
                    dist=dist,
                    candidate=CANDIDATE,
                    mass_rule=mass_rule,
                    cut_policy=cut_policy,
                )

                scores = metrics.evaluate(ds.X, ds.y, result.labels)
                noise_fraction = float(
                    np.mean(result.labels_noise == torque.NOISE_LABEL)
                )

                run.log_evaluation(scores)

                rows.append(
                    {
                        "dataset": ds.spec.paper_name,
                        "variant": variant_name,
                        "candidate": CANDIDATE,
                        "mass_rule": mass_rule,
                        "cut_policy": cut_policy,
                        "k_true": ds.n_clusters,
                        "k_pred": result.n_clusters,
                        "nmi": scores.get("nmi"),
                        "acc": scores.get("acc"),
                        "ari": scores.get("ari"),
                        "silhouette": scores.get("silhouette"),
                        "dbi": scores.get("dbi"),
                        "ch": scores.get("ch"),
                        "noise_fraction": noise_fraction,
                    }
                )

                labels = (
                    result.labels_noise
                    if ds.name == "noisy"
                    else result.labels
                )
                panel_items.append(
                    (
                        f"{ds.spec.paper_name} – {variant_name}",
                        ds.X,
                        labels,
                    )
                )

    return panel_items, rows


@app.cell
def _(ROOT, rows):
    import csv

    output = ROOT / "results" / "03_ablation.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    fields = list(rows[0].keys())
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    return output


@app.cell
def _(ROOT, panel_items, plots):
    figure = plots.cluster_grid(panel_items, ncols=4, panel=3.0)
    figure.savefig(ROOT / "figures" / "03_ablation.png", dpi=200)
    figure
    return figure


@app.cell
def _(mo, rows):
    def fmt(value):
        return "–" if value is None else f"{value:.4f}"

    header = [
        "Dataset",
        "Biến thể",
        "K",
        "NMI",
        "ACC",
        "ARI",
        "Silhouette",
        "DBI",
        "CH",
        "Nhiễu",
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|",
    ]

    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["dataset"]),
                    str(row["variant"]),
                    str(row["k_pred"]),
                    fmt(row["nmi"]),
                    fmt(row["acc"]),
                    fmt(row["ari"]),
                    fmt(row["silhouette"]),
                    fmt(row["dbi"]),
                    fmt(row["ch"]),
                    f'{float(row["noise_fraction"]):.2%}',
                ]
            )
            + " |"
        )

    mo.md("\n".join(lines))
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Nhận xét

        - Bỏ điều kiện mass (`mass_rule=False`) làm kết quả giảm rõ trên
          Unbalanced và Noisy. Điều này cho thấy Eq. (1) giúp hạn chế các
          kết nối không phù hợp.
        - Trên Multi-objective 3, `p7a` và `p7b` làm số cụm giảm từ 6 xuống 4,
          đồng thời NMI, ACC và ARI thấp hơn baseline.
        - `p7a` và `p7b` cho kết quả giống nhau trên các dataset đã thử. Đây là
          quan sát trong phạm vi thí nghiệm này, không phải khẳng định hai
          chính sách luôn tương đương.
        """
    )
    return


if __name__ == "__main__":
    app.run()
