# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo", "numpy", "scipy", "scikit-learn", "matplotlib", "wandb"]
# ///
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Thí nghiệm 1: dữ liệu tổng hợp 2D (T01)

    Tái hiện phần dữ liệu tổng hợp của Table 3A (NMI), Table 3B (ACC) và Table 4 (số cụm) trong bài
    *Autonomous Clustering by Fast Find of Mass and Distance Peaks* (Yang & Lin, IEEE TPAMI 2025),
    bằng cài đặt của nhóm trong `src/`.

    - **Dữ liệu:** 9 bộ do tác giả công bố, notebook tự tải và kiểm tra SHA-256 (`src/data.py`).
    - **Số của bài:** `results/paper_targets.csv`, lấy từ bản thảo `paper/paper.pdf`.
    - **Độ đo:** NMI, ACC (như bài) và ARI (nhóm thêm, bài không có số để so). Bộ Noisy không có nhãn nên
      chỉ so số cụm, kèm Silhouette, DBI và CH.
    - **Log W&B:** mặc định tắt, để người xem không tạo run trùng. Đặt biến môi trường `WANDB_MODE=online`
      trước khi chạy để ghi lên project của nhóm.
    """)
    return


@app.cell
def _():
    import csv
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import numpy as np

    return Path, csv, mo, np, os, subprocess, sys, time


@app.cell
def _(Path, mo, subprocess, sys):
    def find_root():
        """Thư mục gốc repo; nếu chạy trên Molab/Colab (không có sẵn repo) thì tự clone."""
        starts = [Path.cwd()] + ([Path(mo.notebook_dir())] if mo.notebook_dir() else [])
        for start in starts:
            for folder in (start, *start.parents, start / "Clustering_Group14"):
                if (folder / "src" / "torque.py").is_file():
                    return folder.resolve()
        url = "https://github.com/TaVanDuc2005/Clustering_Group14.git"
        subprocess.run(["git", "clone", "--depth", "1", url], check=True)
        return Path("Clustering_Group14").resolve()

    ROOT = find_root()
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))

    import data
    import metrics
    import plots
    import torque
    import tracking

    return ROOT, data, metrics, plots, torque, tracking


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Cấu hình

    **Một cấu hình cho mọi bộ dữ liệu**, không chỉnh riêng từng bộ: `candidate="layer>=1"`, `cut_policy="paper"`
    (Eq. 6 nguyên văn). Nhóm chọn cấu hình này **sau khi đã chạy thử và xem số của bài** (xem `docs/targets.md`,
    mục 4 và 5), nên kết quả khớp không phải là bằng chứng độc lập. Các cấu hình khác nằm trong ablation T05.

    Thuật toán không dùng số ngẫu nhiên. `SEED` chỉ dùng cho phần đảo thứ tự dòng ở mục 5.
    """)
    return


@app.cell
def _(os):
    CANDIDATE = "layer>=1"
    CUT_POLICY = "paper"
    SEED = 0
    N_PERMUTATIONS = 5
    WANDB_MODE = os.environ.get("WANDB_MODE", "disabled")
    return CANDIDATE, CUT_POLICY, N_PERMUTATIONS, SEED, WANDB_MODE


@app.cell
def _(ROOT, csv, data):
    def read_targets():
        """``{(tên dataset trong bài, "K" | "NMI" | "ACC"): {thuật toán: số hoặc None}}``."""
        def number(text):
            try:
                return float(text)
            except ValueError:      # ô trống hoặc "NA"
                return None

        with open(ROOT / "results" / "paper_targets.csv", encoding="utf-8", newline="") as f:
            return {
                (row["dataset"], row["metric"]): {
                    k: number(v) for k, v in row.items() if k not in ("dataset", "metric", "true_k")
                }
                for row in csv.DictReader(f)
            }

    targets = read_targets()
    datasets = [data.load_dataset(name) for name in data.dataset_names("synthetic")]
    return datasets, targets


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Chạy Torque Clustering

    Mỗi bộ: tính ma trận khoảng cách Euclid, dựng cây gộp (Eq. 1–4), cắt kết nối bất thường (Eq. 5–9), tìm điểm nhiễu
    (Eq. 10). NMI, ACC và ARI tính trên nhãn φ, tức là mọi điểm đều có cụm. Thời gian gồm cả bước tính ma trận khoảng cách.
    """)
    return


@app.cell
def _(
    CANDIDATE,
    CUT_POLICY,
    ROOT,
    SEED,
    WANDB_MODE,
    data,
    datasets,
    metrics,
    np,
    plots,
    time,
    torque,
    tracking,
):
    def cluster_panel(ds, result):
        """(tiêu đề, X, nhãn) để vẽ; chỉ bộ Noisy vẽ riêng điểm nhiễu, lý do ở mục 4."""
        labels = result.labels_noise if ds.name == "noisy" else result.labels
        return f"{ds.spec.paper_name} (K = {result.n_clusters})", ds.X, labels

    def run_one(ds):
        """Chạy một dataset, ghi log, trả về kết quả và độ đo."""
        params = {"candidate": CANDIDATE, "cut_policy": CUT_POLICY, "metric": ds.metric}
        with tracking.init_run(
            notebook="01_synthetic", dataset=ds.name, method="torque", seed=SEED, params=params,
            mode=WANDB_MODE, local_dir=str(ROOT / "results" / "runs"),
            extra_config={"data_sha256": ds.spec.sha256, "n": ds.spec.n, "d": ds.spec.d},
        ) as run:
            start = time.perf_counter()
            result = torque.torque_clustering(
                dist=data.distance_matrix(ds), candidate=CANDIDATE, cut_policy=CUT_POLICY
            )
            seconds = time.perf_counter() - start
            scores = metrics.evaluate(ds.X, ds.y, result.labels)
            scores["n_clusters_pred"] = result.n_clusters
            scores["n_clusters_true"] = ds.n_clusters
            scores["noise_fraction"] = float(np.mean(result.labels_noise == torque.NOISE_LABEL))
            run.log_evaluation(scores, runtime_sec=seconds)
            run.log_figure("clusters", plots.cluster_grid([cluster_panel(ds, result)], panel=5))
        return {"ds": ds, "result": result, "scores": scores, "seconds": seconds}

    runs = [run_one(ds) for ds in datasets]
    return cluster_panel, runs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Bài báo so với kết quả của nhóm

    Độ lệch tương đối = (nhóm − bài) / bài × 100%. Bài chỉ in 4 chữ số thập phân, nên độ lệch dưới khoảng 0,01% là do làm tròn.
    """)
    return


@app.cell
def _(mo, runs, targets):
    def fmt(value, digits=4):
        return "–" if value is None else f"{value:.{digits}f}"

    def deviation(ours, paper):
        """Độ lệch tương đối (%), None nếu bài không có số."""
        return None if ours is None or not paper else (ours - paper) / paper * 100

    def percent(value):
        return "–" if value is None else f"{value:+.2f}%"

    def markdown_table(header, rows):
        lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
        return mo.md("\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines))

    comparison = []
    for _r in runs:
        _name, _s = _r["ds"].spec.paper_name, _r["scores"]
        _row = {"dataset": _name, "k_true": _r["ds"].n_clusters}
        for _key, _metric, _ours in (
            ("k", "K", _s["n_clusters_pred"]),
            ("nmi", "NMI", _s.get("nmi")),
            ("acc", "ACC", _s.get("acc")),
        ):
            _paper = targets.get((_name, _metric), {}).get("TC")
            _row |= {f"{_key}_paper": _paper, f"{_key}_ours": _ours, f"{_key}_dev_pct": deviation(_ours, _paper)}
        _row |= {
            "ari_ours": _s.get("ari"), "silhouette": _s["silhouette"], "dbi": _s["dbi"], "ch": _s["ch"],
            "noise_fraction": _s["noise_fraction"], "runtime_sec": _r["seconds"],
        }
        comparison.append(_row)

    markdown_table(
        ["Dataset", "K thật", "K bài", "K nhóm", "NMI bài", "NMI nhóm", "Lệch NMI",
         "ACC bài", "ACC nhóm", "Lệch ACC", "ARI nhóm"],
        [
            [c["dataset"], c["k_true"], fmt(c["k_paper"], 0), c["k_ours"],
             fmt(c["nmi_paper"]), fmt(c["nmi_ours"]), percent(c["nmi_dev_pct"]),
             fmt(c["acc_paper"]), fmt(c["acc_ours"]), percent(c["acc_dev_pct"]), fmt(c["ari_ours"])]
            for c in comparison
        ],
    )
    return comparison, fmt, markdown_table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Độ đo không cần nhãn (Silhouette và CH càng lớn càng tốt, DBI càng nhỏ càng tốt), tỉ lệ điểm nhiễu theo Eq. (10)
    và thời gian chạy. Ba độ đo này ưu tiên cụm lồi, tách rời, nên có thể xấu dù nhãn đúng hoàn toàn: Spectral-path có
    Silhouette gần 0, Multi-objective 1 có DBI rất lớn, trong khi cả hai đều đạt NMI = ACC = 1.
    """)
    return


@app.cell
def _(comparison, fmt, markdown_table):
    markdown_table(
        ["Dataset", "Silhouette", "DBI", "CH", "Điểm nhiễu", "Thời gian (s)"],
        [
            [c["dataset"], fmt(c["silhouette"]), fmt(c["dbi"]), fmt(c["ch"], 1),
             f"{c['noise_fraction']:.2%}", fmt(c["runtime_sec"], 2)]
            for c in comparison
        ],
    )
    return


@app.cell
def _(ROOT, comparison, csv):
    def save_comparison(path):
        """Lưu bảng (không gồm thời gian chạy, vì số đó đổi theo máy)."""
        fields = [k for k in comparison[0] if k != "runtime_sec"]
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for row in comparison:
                writer.writerow({
                    k: "" if v is None else f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()
                })

    save_comparison(ROOT / "results" / "01_synthetic.csv")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### So với 19 thuật toán khác trong bài

    Số của các thuật toán khác và cột **TC (bài)** lấy nguyên từ Table 3A, 3B; cột **TC (nhóm)** là kết quả chạy ở trên.
    Nhóm không chạy lại các thuật toán đó ở đây (baseline tự chạy nằm ở T07).
    """)
    return


@app.cell
def _(comparison, fmt, markdown_table, mo, targets):
    def table_all(metric):
        rows = [c for c in comparison if c[f"{metric.lower()}_ours"] is not None]
        others = [a for a in targets[(rows[0]["dataset"], metric)] if a != "TC"]
        return markdown_table(
            ["Thuật toán", *(c["dataset"] for c in rows)],
            [[a, *(fmt(targets[(c["dataset"], metric)][a]) for c in rows)] for a in others]
            + [["**TC (bài)**", *(fmt(c[f"{metric.lower()}_paper"]) for c in rows)]]
            + [["**TC (nhóm)**", *(fmt(c[f"{metric.lower()}_ours"]) for c in rows)]],
        )

    mo.vstack([mo.md("**NMI (Table 3A)**"), table_all("NMI"), mo.md("**ACC (Table 3B)**"), table_all("ACC")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Hình phân cụm

    Màu là cụm do Torque Clustering tìm được (nhãn φ, đúng nhãn dùng để tính độ đo). Riêng bộ Noisy có nhiễu thật nên
    vẽ thêm điểm nhiễu theo Eq. (10) bằng dấu x xám.

    **Lưu ý về bước tìm nhiễu:** Eq. (10) cũng đánh dấu nhiễu ở các bộ không có nhiễu, nhiều nhất là Unbalanced
    (41% số điểm, đều nằm trong cụm lớn thưa). Vì vậy chỉ nên bật bước này khi biết dữ liệu có nhiễu.
    """)
    return


@app.cell
def _(ROOT, cluster_panel, plots, runs):
    figure = plots.cluster_grid(cluster_panel(r["ds"], r["result"]) for r in runs)
    figure.savefig(ROOT / "figures" / "01_synthetic.png", dpi=200)
    figure
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Kết quả có phụ thuộc thứ tự dòng không?

    Khi có các khoảng cách bằng nhau, thuật toán phải chọn một trong các láng giềng, và bài báo không nói chọn thế nào.
    Nhóm chọn theo chỉ số nhỏ nhất, nên đảo thứ tự dòng có thể đổi kết quả. Phần này đảo ngẫu nhiên thứ tự dòng rồi chạy
    lại. **Bảng ở mục 3 luôn dùng thứ tự dòng gốc.**

    Kết quả: cả 9 bộ cho cùng phân cụm ở mọi lần đảo (ARI = 1).
    """)
    return


@app.cell
def _(
    CANDIDATE,
    CUT_POLICY,
    N_PERMUTATIONS,
    SEED,
    data,
    fmt,
    markdown_table,
    metrics,
    np,
    runs,
    torque,
):
    def permuted(run):
        """Chạy lại với thứ tự dòng đã đảo; so với nhãn chạy ở thứ tự gốc bằng ARI."""
        dist = data.distance_matrix(run["ds"])
        rng = np.random.default_rng(SEED)
        found = []
        for _ in range(N_PERMUTATIONS):
            order = rng.permutation(len(dist))
            labels = torque.torque_clustering(
                dist=dist[np.ix_(order, order)], candidate=CANDIDATE, cut_policy=CUT_POLICY
            ).labels
            found.append((len(np.unique(labels)), metrics.ari(run["result"].labels[order], labels)))
        return found

    _rows = []
    for _r in runs:
        _found = permuted(_r)
        _rows.append([
            _r["ds"].spec.paper_name, _r["result"].n_clusters,
            ", ".join(str(k) for k in sorted({k for k, _ in _found})), fmt(min(a for _, a in _found)),
        ])
    markdown_table(["Dataset", "K (thứ tự gốc)", f"K ({N_PERMUTATIONS} lần đảo)", "ARI nhỏ nhất so với thứ tự gốc"], _rows)
    return


if __name__ == "__main__":
    app.run()
