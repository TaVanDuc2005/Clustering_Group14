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
    # Thí nghiệm 2: dữ liệu thực và dữ liệu lớn (T02)

    Tái hiện phần dữ liệu thực của Table 3A (NMI), Table 3B (ACC) và Table 4 (số cụm) trong bài
    *Autonomous Clustering by Fast Find of Mass and Distance Peaks* (Yang & Lin, IEEE TPAMI 2025),
    bằng cài đặt của nhóm trong `src/`.

    - **Dữ liệu:** 8 bộ do tác giả công bố, notebook tự tải (khoảng 116 MB) và kiểm tra SHA-256 (`src/data.py`).
      Ba bộ MNIST, COIL-100, OFD-F100 nằm ngoài phạm vi, lý do ở `docs/targets.md` mục 3.
    - **Số của bài:** `results/paper_targets.csv`, lấy từ bản thảo `paper/paper.pdf`.
    - **Độ đo:** NMI, ACC (như bài) và ARI (nhóm thêm, bài không có số để so).
    - **Thời gian:** phần lớn là 11 lần đảo thứ tự dòng của Shuttle ở mục 5, chạy song song 4 luồng.
      Đặt `SHUTTLE_PERMUTATIONS=0` để bỏ qua.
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
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial
    from pathlib import Path

    import marimo as mo
    import numpy as np
    from sklearn.decomposition import PCA

    return (
        PCA,
        Path,
        ThreadPoolExecutor,
        csv,
        mo,
        np,
        os,
        partial,
        subprocess,
        sys,
        time,
    )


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
    import torque_large
    import tracking

    return ROOT, data, metrics, plots, torque, torque_large, tracking


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Cấu hình

    **Một cấu hình cho mọi bộ dữ liệu**, giống hệt thí nghiệm 1: `candidate="layer>=1"`, `cut_policy="paper"`
    (Eq. 6 nguyên văn). Nhóm chọn cấu hình này **sau khi đã chạy thử và xem số của bài** (xem `docs/targets.md`,
    mục 4 và 5), nên kết quả khớp không phải là bằng chứng độc lập. Các cấu hình khác nằm trong ablation T05.

    **Khoảng cách** do nhóm xác định, vì bài không nêu: cosine cho 6 bộ, theo script công bố của tác giả;
    Euclid cho Atom và Cell-track, **suy ra từ việc khớp số của bài** (`docs/targets.md` mục 4).

    **Shuttle** (58 000 điểm) cần khoảng 27 GB cho ma trận khoảng cách, nên chạy bằng `src/torque_large.py`
    (MST, không cần ma trận). Các bộ còn lại dùng `src/torque.py`.

    Thuật toán không dùng số ngẫu nhiên. `SEED` dùng cho việc đảo thứ tự dòng, lấy mẫu Silhouette và PCA.
    """)
    return


@app.cell
def _(os):
    CANDIDATE = "layer>=1"
    CUT_POLICY = "paper"
    SEED = 0
    N_PERMUTATIONS = 5
    SHUTTLE_PERMUTATIONS = int(os.environ.get("SHUTTLE_PERMUTATIONS", "11"))
    WANDB_MODE = os.environ.get("WANDB_MODE", "disabled")
    return (
        CANDIDATE,
        CUT_POLICY,
        N_PERMUTATIONS,
        SEED,
        SHUTTLE_PERMUTATIONS,
        WANDB_MODE,
    )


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
    datasets = [data.load_dataset(name) for name in data.dataset_names("real")]
    return datasets, targets


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Chạy Torque Clustering

    Mỗi bộ: tính khoảng cách, dựng cây gộp (Eq. 1–4), cắt kết nối bất thường (Eq. 5–9), tìm điểm nhiễu (Eq. 10).
    NMI, ACC và ARI tính trên nhãn φ, tức là mọi điểm đều có cụm. Thời gian gồm cả bước tính khoảng cách.

    Silhouette, DBI và CH dùng khoảng cách Euclid. Với các bộ dùng cosine, nhóm chia mỗi dòng cho độ dài của nó trước
    khi tính, để ba độ đo này cùng bỏ qua độ dài vector như lúc phân cụm. Silhouette của Shuttle tính trên mẫu 10 000 điểm.
    """)
    return


@app.cell
def _(
    CANDIDATE,
    CUT_POLICY,
    PCA,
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
    torque_large,
    tracking,
):
    matrices = {}     # ma trận khoảng cách đã tính, để mục 5 không phải tính lại

    def cluster(ds, order=None):
        """Phân cụm một bộ (``order``: thứ tự dòng mới); Shuttle dùng bản cho dữ liệu lớn."""
        config = {"candidate": CANDIDATE, "cut_policy": CUT_POLICY}
        if ds.name == "shuttle":
            X = ds.X if order is None else ds.X[order]
            return torque_large.torque_clustering_large(X, metric=ds.metric, **config)
        if ds.name not in matrices:
            matrices[ds.name] = data.distance_matrix(ds)
        dist = matrices[ds.name]
        if order is not None:
            dist = dist[np.ix_(order, order)]
        return torque.torque_clustering(dist=dist, **config)

    def features(ds):
        """X dùng cho độ đo không cần nhãn và để vẽ: bộ cosine được chuẩn hóa về vector đơn vị."""
        return ds.X / np.linalg.norm(ds.X, axis=1, keepdims=True) if ds.metric == "cosine" else ds.X

    def cluster_panels(run):
        """Hai hình (nhãn thật, cụm tìm được) trên cùng hai thành phần chính PCA."""
        ds, result = run["ds"], run["result"]
        Z = PCA(2, random_state=SEED).fit_transform(features(ds))
        return [
            (f"{ds.spec.paper_name}: nhãn thật (K = {ds.n_clusters})", Z, ds.y),
            (f"{ds.spec.paper_name}: nhóm (K = {result.n_clusters})", Z, result.labels),
        ]

    def run_one(ds):
        """Chạy một dataset, ghi log, trả về kết quả và độ đo."""
        params = {"candidate": CANDIDATE, "cut_policy": CUT_POLICY, "metric": ds.metric}
        with tracking.init_run(
            notebook="02_real_world", dataset=ds.name, method="torque", seed=SEED, params=params,
            mode=WANDB_MODE, local_dir=str(ROOT / "results" / "runs"),
            extra_config={"data_sha256": ds.spec.sha256, "n": ds.spec.n, "d": ds.spec.d},
        ) as run:
            start = time.perf_counter()
            result = cluster(ds)
            seconds = time.perf_counter() - start
            scores = metrics.evaluate(
                features(ds), ds.y, result.labels,
                sample_size=10_000 if ds.name == "shuttle" else None, random_state=SEED,
            )
            scores["n_clusters_pred"] = result.n_clusters
            scores["n_clusters_true"] = ds.n_clusters
            scores["noise_fraction"] = float(np.mean(result.labels_noise == torque.NOISE_LABEL))
            run.log_evaluation(scores, runtime_sec=seconds)
            out = {"ds": ds, "result": result, "scores": scores, "seconds": seconds}
            out["panels"] = cluster_panels(out)
            run.log_figure("clusters", plots.cluster_grid(out["panels"], panel=4))
        return out

    runs = [run_one(ds) for ds in datasets]
    return cluster, runs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Bài báo so với kết quả của nhóm

    Độ lệch tương đối = (nhóm − bài) / bài × 100%. Bài chỉ in 4 chữ số thập phân, nên độ lệch dưới khoảng 0,01% là do làm tròn.
    Cột **Khớp**: K, NMI và ACC đều trùng số của bài khi làm tròn đến 4 chữ số.

    **5/8 bộ khớp.** Ba bộ lệch:

    - **Zoo:** đúng số cụm, ACC kém đúng 1 mẫu (92/101 so với 93/101).
    - **Haberman:** ra 95 cụm thay vì 3, nên ACC rất thấp. NMI lại cao hơn bài, nhưng đó **không** phải là tốt hơn: NMI dễ
      tăng khi chia thành nhiều cụm nhỏ, còn ARI chỉ 0,0013, tức gần như gán ngẫu nhiên.
    - **Shuttle:** ra 3 cụm thay vì 4. ACC gần bằng bài, NMI thấp hơn. Kết quả bộ này phụ thuộc cách chọn khi có các
      khoảng cách bằng nhau, xem mục 5.

    Phân tích nguyên nhân nằm ở T04.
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
        _row = {"dataset": _name, "distance": _r["ds"].metric, "k_true": _r["ds"].n_clusters}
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
        _row["match"] = _row["k_ours"] == _row["k_paper"] and all(
            round(_row[f"{m}_ours"], 4) == _row[f"{m}_paper"] for m in ("nmi", "acc")
        )
        comparison.append(_row)

    markdown_table(
        ["Dataset", "K thật", "K bài", "K nhóm", "NMI bài", "NMI nhóm", "Lệch NMI",
         "ACC bài", "ACC nhóm", "Lệch ACC", "ARI nhóm", "Khớp"],
        [
            [c["dataset"], c["k_true"], fmt(c["k_paper"], 0), c["k_ours"],
             fmt(c["nmi_paper"]), fmt(c["nmi_ours"]), percent(c["nmi_dev_pct"]),
             fmt(c["acc_paper"]), fmt(c["acc_ours"]), percent(c["acc_dev_pct"]), fmt(c["ari_ours"]),
             "có" if c["match"] else "không"]
            for c in comparison
        ],
    )
    return comparison, fmt, markdown_table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Độ đo không cần nhãn (Silhouette và CH càng lớn càng tốt, DBI càng nhỏ càng tốt), tỉ lệ điểm nhiễu theo Eq. (10)
    và thời gian chạy.
    """)
    return


@app.cell
def _(comparison, fmt, markdown_table):
    markdown_table(
        ["Dataset", "Khoảng cách", "Silhouette", "DBI", "CH", "Điểm nhiễu", "Thời gian (s)"],
        [
            [c["dataset"], c["distance"], fmt(c["silhouette"]), fmt(c["dbi"]), fmt(c["ch"], 1),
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

    save_comparison(ROOT / "results" / "02_real_world.csv")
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

    Dữ liệu nhiều chiều nên chiếu xuống hai thành phần chính (PCA, sau khi chuẩn hóa dòng nếu dùng cosine) để xem. Mỗi bộ
    có hai hình: nhãn thật và cụm tìm được. Màu hai hình không tương ứng nhau, và lặp lại khi có hơn 20 cụm.
    Hai cụm chồng nhau trên hình vẫn có thể tách rời trong không gian gốc.
    """)
    return


@app.cell
def _(ROOT, plots, runs):
    figure = plots.cluster_grid([p for r in runs for p in r["panels"]], ncols=4)
    figure.savefig(ROOT / "figures" / "02_real_world.png", dpi=150)
    figure
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Kết quả có phụ thuộc thứ tự dòng không?

    Khi có các khoảng cách bằng nhau, thuật toán phải chọn một trong các láng giềng, và bài báo không nói chọn thế nào.
    Nhóm chọn theo chỉ số nhỏ nhất, nên đảo thứ tự dòng có thể đổi kết quả. Phần này đảo ngẫu nhiên thứ tự dòng rồi chạy
    lại. **Bảng ở mục 3 luôn dùng thứ tự dòng gốc**, không chọn lần đảo cho số gần bài nhất.
    """)
    return


@app.cell
def _(
    N_PERMUTATIONS,
    SEED,
    SHUTTLE_PERMUTATIONS,
    ThreadPoolExecutor,
    cluster,
    fmt,
    markdown_table,
    metrics,
    np,
    partial,
    runs,
):
    def permuted(run, seed):
        """Chạy lại với thứ tự dòng đảo theo ``seed``; so với nhãn chạy ở thứ tự gốc bằng ARI."""
        ds = run["ds"]
        order = np.random.default_rng(seed).permutation(len(ds.X))
        labels = cluster(ds, order).labels
        y = ds.y[order]
        return {
            "dataset": ds.spec.paper_name, "order": f"seed {seed}", "k": len(np.unique(labels)),
            "nmi": metrics.nmi(y, labels), "acc": metrics.clustering_accuracy(y, labels),
            "ari_vs_original": metrics.ari(run["result"].labels[order], labels),
        }

    permutations = []
    for _r in runs:
        _times = SHUTTLE_PERMUTATIONS if _r["ds"].name == "shuttle" else N_PERMUTATIONS
        with ThreadPoolExecutor(4) as _pool:      # kết quả không phụ thuộc số luồng
            _found = list(_pool.map(partial(permuted, _r), range(SEED, SEED + _times)))
        permutations += [
            {"dataset": _r["ds"].spec.paper_name, "order": "gốc", "k": _r["result"].n_clusters,
             "nmi": _r["scores"]["nmi"], "acc": _r["scores"]["acc"], "ari_vs_original": 1.0},
            *_found,
        ]

    def permutation_row(name):
        found = [p for p in permutations if p["dataset"] == name]
        def span(key):
            low, high = min(p[key] for p in found), max(p[key] for p in found)
            return fmt(low) if fmt(low) == fmt(high) else f"{fmt(low)} – {fmt(high)}"
        return [name, len(found) - 1, found[0]["k"], ", ".join(map(str, sorted({p["k"] for p in found}))),
                span("nmi"), span("acc"), fmt(min(p["ari_vs_original"] for p in found))]

    markdown_table(
        ["Dataset", "Số lần đảo", "K (thứ tự gốc)", "Các K gặp", "NMI", "ACC", "ARI nhỏ nhất so với thứ tự gốc"],
        [permutation_row(r["ds"].spec.paper_name) for r in runs],
    )
    return (permutations,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Riêng Shuttle**, gộp các lần chạy (gồm thứ tự gốc) theo kết quả:
    """)
    return


@app.cell
def _(ROOT, SHUTTLE_PERMUTATIONS, csv, fmt, markdown_table, permutations):
    shuttle_runs = [p for p in permutations if p["dataset"] == "Shuttle"]
    if SHUTTLE_PERMUTATIONS:      # bỏ qua phần đảo thì giữ nguyên file cũ
        with open(ROOT / "results" / "02_shuttle_permutations.csv", "w", encoding="utf-8", newline="") as _f:
            _writer = csv.writer(_f, lineterminator="\n")
            _writer.writerow(["order", "k", "nmi", "acc", "ari_vs_original"])
            for _p in shuttle_runs:
                _writer.writerow([_p["order"], _p["k"],
                                  *(f"{_p[c]:.6f}" for c in ("nmi", "acc", "ari_vs_original"))])

    _groups = {}
    for _p in shuttle_runs:
        _groups.setdefault((_p["k"], fmt(_p["nmi"]), fmt(_p["acc"])), []).append(_p["order"])
    markdown_table(
        ["K", "NMI", "ACC", "Số lần", "Thứ tự dòng"],
        [[*key, len(orders), ", ".join(orders)] for key, orders in sorted(_groups.items())],
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - 7 bộ còn lại cho cùng phân cụm ở mọi lần đảo, nên sai lệch ở Haberman và Zoo không do thứ tự dòng.
    - Shuttle có nhiều khoảng cách bằng nhau nên kết quả đổi giữa K = 3 và K = 7; không lần nào trong bảng ra K = 4 như bài.
    - Bản code trước PR #16 để sai số làm tròn của từng máy quyết định khi hòa. Khi đó, cùng thứ tự dòng gốc, Windows ra K = 7
      còn macOS ra K = 4, **đúng số của bài** (NMI 0,6389; ACC 0,9063). Bản hiện tại không còn phụ thuộc sai số làm tròn
      (`docs/C05_du_lieu_lon.md` mục 6).
    - Vậy số của bài có thể chỉ là một trong các kết quả do cách chọn khi hòa. Báo cáo cần ghi khoảng dao động này bên cạnh
      số ở mục 3.
    """)
    return


if __name__ == "__main__":
    app.run()
