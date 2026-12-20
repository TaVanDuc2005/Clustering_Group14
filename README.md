# Clustering_Group14 — Torque Clustering

Đồ án **Phân cụm và ứng dụng** – môn Khai thác dữ liệu (HCMUS).

Nhóm đọc hiểu, phân tích phê bình và tái hiện thực nghiệm của bài báo:

> J. Yang and C.-T. Lin, “Autonomous Clustering by Fast Find of Mass and Distance Peaks,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 47, no. 7, pp. 5336–5349, Jul. 2025.
> DOI: [10.1109/TPAMI.2025.3535743](https://doi.org/10.1109/TPAMI.2025.3535743) · [IEEE Xplore](https://ieeexplore.ieee.org/document/10856563) · Bản PDF: [`paper/paper.pdf`](paper/paper.pdf)

Đề bài: https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/

---

## Mục lục

1. [Thành viên và phân công](#1-thành-viên-và-phân-công)
2. [Liên kết nộp bài và bảng ánh xạ Notebook ↔ Colab ↔ W&B](#2-liên-kết-nộp-bài-và-bảng-ánh-xạ-notebook--colab--wb)
3. [Tóm tắt kết quả](#3-tóm-tắt-kết-quả)
4. [Cấu trúc repository](#4-cấu-trúc-repository)
5. [Cài đặt môi trường](#5-cài-đặt-môi-trường)
6. [Chạy chương trình](#6-chạy-chương-trình)
7. [Dữ liệu thực nghiệm](#7-dữ-liệu-thực-nghiệm)
8. [Experiment tracking với W&B](#8-experiment-tracking-với-wb)
9. [Quy trình tái lập](#9-quy-trình-tái-lập)
10. [Quy trình làm việc với Git](#10-quy-trình-làm-việc-với-git)
11. [Báo cáo cuối cùng](#11-báo-cáo-cuối-cùng)

---

## 1. Thành viên và phân công

### 1.1. Thành viên

| MSSV | Họ tên | Vai trò chính |
|---|---|---|
| 23127528 | Tạ Văn Đức | Cài đặt lõi thuật toán (`torque.py`, `torque_large.py`), dữ liệu, notebook T01/T02, ký hiệu và pipeline |
| 24127280 | Nguyễn Khang Hy | Metrics, W&B tracking, phần cắt/tự chọn số cụm, độ phức tạp, ablation, dataset mới |
| 24127541 | Lỗ Chí Thành | Bối cảnh và các phương pháp trước, baseline, so sánh sai lệch, hình T09, báo cáo, nộp bài |

### 1.2. Bảng phân công

Bảng gốc được quản lý tại [Google Sheets – Phân công đồ án](https://docs.google.com/spreadsheets/d/1hzCylivZSoYmuvM_RlLTVG6plnTh6Z7hcSPnMBZSn0s/edit?usp=sharing).

Tên viết tắt: **Đức** = Tạ Văn Đức, **Hy** = Nguyễn Khang Hy, **Thành** = Lỗ Chí Thành.

| ID | Công việc | Phụ trách | Review | Sản phẩm |
|---|---|---|---|---|
| K01 | Đăng ký bài báo trên bảng của lớp | Đức | Cả nhóm | Dòng đăng ký của nhóm |
| K02 | Chụp minh chứng Q1/SCIE (wos-journal.info) | Thành | Cả nhóm | [`docs/minh_chung.png`](docs/minh_chung.png) |
| K03 | Tạo repo GitHub, cấu trúc thư mục, README khung | Đức | Cả nhóm | Repository này |
| K04 | Project W&B, quy ước run/config/seed, hàm log chung | Hy | Đức | [`src/tracking.py`](src/tracking.py) |
| K05 | Họp thống nhất ký hiệu và cách hiểu thuật toán | Đức | Cả nhóm | [`docs/notation.md`](docs/notation.md) |
| K06 | Liệt kê dataset, số liệu mục tiêu, chốt phạm vi | Đức | Hy | [`docs/targets.md`](docs/targets.md), [`results/paper_targets.csv`](results/paper_targets.csv) |
| P01 | Bối cảnh, động lực, phân loại đóng góp | Thành | Hy | [`docs/P01_context_contributions.md`](docs/P01_context_contributions.md) |
| P02 | Phân tích ≥2 phương pháp trước (DPC, HAC/FINCH) | Thành | Đức | [`docs/P02_prior_methods.md`](docs/P02_prior_methods.md) |
| P03 | Ký hiệu, quy tắc gộp theo mass, công thức M, D, τ | Đức | Hy | [`docs/P03_quy_tac_gop.md`](docs/P03_quy_tac_gop.md) |
| P04 | Sơ đồ pipeline (TikZ) | Đức | Hy | [`figures/pipeline.pdf`](figures/pipeline.pdf), [`figures/pipeline.tex`](figures/pipeline.tex) |
| P05 | Phần tự động: mass/distance peaks, tự chọn số cụm, nhiễu | Hy | Đức | [`docs/P05_tu_dong_chon_cum.md`](docs/P05_tu_dong_chon_cum.md) |
| P06 | Độ phức tạp thời gian/bộ nhớ | Hy | Đức | [`docs/complexity.md`](docs/complexity.md), [`results/complexity_benchmark.csv`](results/complexity_benchmark.csv) |
| C01 | Module metrics: ACC, NMI, ARI, Silhouette, DBI, CH | Hy | Đức | [`src/metrics.py`](src/metrics.py), [`tests/test_metrics.py`](tests/test_metrics.py) |
| C02 | Data loader tự tải, ghi nguồn và SHA-256 | Đức | Hy | [`src/data.py`](src/data.py) |
| C03 | Lõi Torque Clustering: gộp theo mass, các tầng, cạnh (M, D, τ) | Đức | Hy | [`src/torque.py`](src/torque.py) |
| C04 | Cắt cạnh bất thường, tự chọn số cụm, phát hiện nhiễu | Hy | Đức | [`src/torque_cut.py`](src/torque_cut.py) |
| C05 | Bản dữ liệu lớn: kNN + MST (Borůvka) | Đức | Hy | [`src/torque_large.py`](src/torque_large.py), [`docs/C05_du_lieu_lon.md`](docs/C05_du_lieu_lon.md) |
| C06 | Kiểm thử đúng đắn: ví dụ tay 8 điểm, đối chiếu code gốc | Hy | Đức | [`tests/`](tests/), [`docs/C06_doi_chieu.md`](docs/C06_doi_chieu.md) |
| T01 | Notebook 1: dữ liệu tổng hợp 2D | Đức | Hy | [`notebooks/01_synthetic.py`](notebooks/01_synthetic.py) |
| T02 | Notebook 2: dữ liệu thực / dữ liệu lớn | Đức | Hy | [`notebooks/02_real_world.py`](notebooks/02_real_world.py) |
| T03 | Bảng bài báo vs tái hiện, độ lệch tương đối | Thành | Đức | [`results/compare.csv`](results/compare.csv), [`results/compare_summary.csv`](results/compare_summary.csv) |
| T04 | Phân tích nguyên nhân sai lệch | Thành | Đức | [`docs/T04_analysis.md`](docs/T04_analysis.md) |
| T05 | Ablation tự thiết kế | Hy | Đức | [`notebooks/03_ablation.py`](notebooks/03_ablation.py) |
| T06 | Dataset mới ngoài bài báo (Iris) | Hy | Đức | [`notebooks/04_new_dataset.py`](notebooks/04_new_dataset.py) |
| T07 | Baseline sklearn (K-means, HAC, HDBSCAN) | Thành | Hy | [`scripts/run_baselines.py`](scripts/run_baselines.py), [`results/baselines.csv`](results/baselines.csv) |
| T08 | Đăng notebook và lập bảng notebook ↔ nền tảng ↔ W&B | Hy | Đức | Bảng ở [mục 2.2](#22-bảng-ánh-xạ-notebook--colab--wb) |
| T09 | Decision graph, TGap, các tầng gộp | Thành | Đức | [`figures/t09_*.png`](figures/), [`scripts/make_t09_figures.py`](scripts/make_t09_figures.py) |
| R01 | Khung báo cáo IEEE trên Overleaf | Hy | Thành | Project Overleaf của nhóm |
| R02 | Mục 2 – Introduction | Thành | Hy | [`docs/sections.md`](docs/sections.md) |
| R03 | Mục 3.1–3.3 – Method | Đức | Hy | Overleaf |
| R04 | Mục 3.4–3.5 – Phần tự động + độ phức tạp | Hy | Đức | Overleaf |
| R05 | Mục 4.1–4.2 – Điểm mạnh, giả định | Thành | Hy | [`docs/sections.md`](docs/sections.md) |
| R06 | Mục 4.3–4.4 – Hạn chế, hướng phát triển | Hy | Đức | Overleaf |
| R07 | Mục 5.1–5.2 – Tái hiện và sai lệch | Thành | Đức | Overleaf |
| R08 | Mục 5.3–5.4 – Ablation và dataset mới | Hy | Đức | Overleaf |
| R09 | Summary, Conclusion, References (≥5 tài liệu liên quan) | Thành | Hy | Overleaf |
| R10 | Rà soát cuối, chèn hình, xuất `Report.pdf` (10–15 trang) | Thành | Cả nhóm | `Report.pdf` ở thư mục gốc |
| N01 | README hoàn chỉnh | Thành | Đức | File này |
| N02 | Chạy lại toàn bộ notebook từ trạng thái sạch, đối chiếu số W&B với báo cáo | Thành | Đức | Chạy lại 4 notebook và đối chiếu W&B |
| N03 | Nộp link repo lên Moodle | Thành | Hy | Ảnh chụp xác nhận |

---

## 2. Liên kết nộp bài và bảng ánh xạ Notebook ↔ Colab ↔ W&B

### 2.1. Liên kết

| Hạng mục | Liên kết |
|---|---|
| GitHub repository (link nộp Moodle) | [TaVanDuc2005/Clustering_Group14](https://github.com/TaVanDuc2005/Clustering_Group14) |
| Báo cáo cuối cùng | [`Report.pdf`](Report.pdf) |
| Bài báo gốc | [`paper/paper.pdf`](paper/paper.pdf) |
| **Project W&B tổng** | [hcmus-torque-clustering/torque-clustering](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering) |

### 2.2. Bảng ánh xạ Notebook ↔ Colab ↔ W&B

| # | Notebook (marimo) | Nội dung | Task | Colab (xem công khai) | W&B experiment (group) |
|---|---|---|---|---|---|
| 01 | [`01_synthetic.py`](notebooks/01_synthetic.py) | Thực nghiệm chính 1: 9 bộ dữ liệu tổng hợp 2D | T01 | [Mở Colab](https://colab.research.google.com/github/TaVanDuc2005/Clustering_Group14/blob/main/notebooks/01_synthetic.ipynb) | [`01_synthetic`](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering/groups/01_synthetic) |
| 02 | [`02_real_world.py`](notebooks/02_real_world.py) | Thực nghiệm chính 2: 8 bộ dữ liệu thực | T02 | [Mở Colab](https://colab.research.google.com/github/TaVanDuc2005/Clustering_Group14/blob/main/notebooks/02_real_world.ipynb) | [`02_real_world`](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering/groups/02_real_world) |
| 03 | [`03_ablation.py`](notebooks/03_ablation.py) | Ablation tự thiết kế (bỏ quy tắc mass, chính sách cắt p7a/p7b) | T05 | [Mở Colab](https://colab.research.google.com/github/TaVanDuc2005/Clustering_Group14/blob/main/notebooks/03_ablation.ipynb) | [`03_ablation`](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering/groups/03_ablation) |
| 04 | [`04_new_dataset.py`](notebooks/04_new_dataset.py) | Dataset mới ngoài bài báo: Iris | T06 | [Mở Colab](https://colab.research.google.com/github/TaVanDuc2005/Clustering_Group14/blob/main/notebooks/04_new_dataset.ipynb) | [`04_new_dataset`](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering/groups/04_new_dataset) |

Mỗi run trên W&B đặt tên theo quy ước `<notebook>__<dataset>__<method>__s<seed>`, ví dụ `01_synthetic__flame__torque__s0`. Config có đủ dataset, tham số thuật toán, seed, phiên bản thư viện và git commit. Bản JSON cục bộ của từng run nằm ở [`results/runs/`](results/runs/) để đối chiếu khi không truy cập được W&B.

### 2.3. Về nền tảng Molab

Đề bài yêu cầu Molab. Theo xác nhận của giảng viên ngày 06/12, do Molab có waitlist và nhóm chưa được cấp tài khoản kịp hạn, nhóm dùng **Google Colab** thay thế. Notebook được viết bằng marimo (`.py`), sau đó xuất sang Jupyter (`.ipynb`) để chạy trên Colab. Nếu sau này có tài khoản Molab, chỉ cần thêm một cột Molab vào bảng 2.2.

---

## 3. Tóm tắt kết quả

Toàn bộ số liệu dưới đây lấy từ [`results/compare_summary.csv`](results/compare_summary.csv) và các file CSV khác trong `results/`. Số của bài báo lấy từ Bảng 2–4 (xem [`docs/targets.md`](docs/targets.md)).

### 3.1. Tái hiện kết quả chính (Torque Clustering)

Một dòng được tính là **khớp** khi K, NMI và ACC trùng với bài báo ở 4 chữ số thập phân. Kết quả: **14/17 bộ dữ liệu khớp** (9/9 tổng hợp, 5/8 thực).

| Dataset | K bài | K nhóm | NMI bài | NMI nhóm | ACC bài | ACC nhóm | Khớp |
|---|---:|---:|---:|---:|---:|---:|---|
| Highly overlapping | 15 | 15 | 0.9568 | 0.9568 | 0.9714 | 0.9714 | Có |
| FLAME | 2 | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Có |
| Spectral-path | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Có |
| Unbalanced | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Có |
| Noisy | 5 | 5 | – | – | – | – | Có (chỉ so K) |
| Heterogeneous geometric | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Có |
| Multi-objective 1 | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Có |
| Multi-objective 2 | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Có |
| Multi-objective 3 | 6 | 6 | 0.9925 | 0.9925 | 0.9980 | 0.9980 | Có |
| Shuttle | 4 | 3 | 0.6389 | 0.5564 | 0.9063 | 0.9057 | Không |
| RNA-seq | 5 | 5 | 0.9948 | 0.9948 | 0.9988 | 0.9988 | Có |
| Haberman | 3 | 95 | 0.0847 | 0.1464 | 0.7549 | 0.0359 | Không |
| Zoo | 6 | 6 | 0.8988 | 0.8913 | 0.9208 | 0.9109 | Không |
| Atom | 2 | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Có |
| Soybean | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Có |
| Cell-track | 2 | 2 | 0.4592 | 0.4592 | 0.8750 | 0.8750 | Có |
| CMU-PIE | 68 | 68 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Có |

Độ lệch tương đối từng chỉ số có trong [`results/compare.csv`](results/compare.csv). Ngoài NMI/ACC của bài báo, nhóm còn báo cáo ARI, Silhouette, DBI, CH và tỷ lệ nhiễu cho mọi dataset trong [`results/01_synthetic.csv`](results/01_synthetic.csv) và [`results/02_real_world.csv`](results/02_real_world.csv).

### 3.2. Ba trường hợp sai lệch (chi tiết ở [`docs/T04_analysis.md`](docs/T04_analysis.md))

- **Haberman:** Nhóm thu 95 cụm thay vì 3. Khi cho trước K=3, cùng cây gộp đó cho NMI 0,0847 và ACC 0,7549, đúng bằng số của bài. Vậy cây gộp đúng, sai lệch nằm ở bước chọn số cạnh cắt.
- **Shuttle:** nhóm K=3, bài K=4. ACC gần như bằng nhau (0.9057 so với 0.9063) nhưng NMI thấp hơn. Kết quả phụ thuộc thứ tự dòng khi có nhiều khoảng cách bằng nhau (tie-breaking), xem [`results/02_shuttle_permutations.csv`](results/02_shuttle_permutations.csv).
- **Zoo:** đúng K=6 nhưng ACC thấp hơn 0.01. Đúng số cụm không đảm bảo phân hoạch trùng khớp.

### 3.3. Ablation study tự thiết kế

Nguồn: [`results/03_ablation.csv`](results/03_ablation.csv).

| Dataset | Biến thể | K thật | K dự đoán | NMI | ACC |
|---|---|---:|---:|---:|---:|
| Unbalanced | baseline | 3 | 3 | 1.000 | 1.000 |
| Unbalanced | bỏ quy tắc mass | 3 | 8 | 0.572 | 0.456 |
| Noisy | baseline | 5 | 5 | – | – |
| Noisy | bỏ quy tắc mass | 5 | 3 | – | – |
| Multi-objective 3 | baseline | 6 | 6 | 0.993 | 0.998 |
| Multi-objective 3 | chính sách cắt p7a / p7b | 6 | 4 | 0.920 | 0.835 |
| FLAME | mọi biến thể | 2 | 2 | 1.000 | 1.000 |

Nhận xét: Trên bộ dữ liệu Haberman, P7a/P7b cho thấy sự cải thiện khi áp dụng với cấu hình `layer>=1`: số cụm giảm từ K=3 xuống K=2, NMI tăng từ 0,0847 lên 0,0909 và ACC tăng từ 0,7549 lên 0,7680. Tuy nhiên, khi sử dụng cấu hình `all`, kết quả vẫn giữ nguyên K=3, NMI=0,0847 và ACC=0,7549. Do đó, P7a/P7b có cải thiện trong một cấu hình cụ thể, nhưng chưa đủ cơ sở để kết luận rằng chúng đã khắc phục hoàn toàn vấn đề tái tạo kết quả trên Haberman.

### 3.4. Dataset mới: Iris

Nguồn: [`results/04_new_dataset.csv`](results/04_new_dataset.csv).

| Phương pháp | K dự đoán | ACC | NMI | ARI |
|---|---:|---:|---:|---:|
| Torque (tự chọn K) | 2 | 0.667 | 0.761 | 0.568 |
| Torque (đưa K=3) | 3 | 0.960 | 0.871 | 0.886 |
| K-means (K=3) | 3 | 0.893 | 0.758 | 0.730 |

Khi tự chọn K, Torque gộp hai loài chồng lấn (versicolor và virginica) thành một cụm. Khi biết K=3, Torque vượt K-means.

### 3.5. Baseline và độ phức tạp

- **Baseline** ([`results/baselines.csv`](results/baselines.csv)): K-means, HAC (average, single) và HDBSCAN trên FLAME, Unbalanced, Atom, Zoo. K-means/HAC được cấp K thật nên là đối chứng có lợi thế hơn Torque.
- **Độ phức tạp** ([`results/complexity_benchmark.csv`](results/complexity_benchmark.csv)): với n = 5000 điểm 2D, bản ma trận đầy đủ mất 0.73 s, bản kNN+MST mất 0.085 s; bản kNN+MST chạy 20 000 điểm trong 0.43 s mà không cần ma trận n×n.

### 3.6. Kiểm thử

195 test pass, 3 xfail (chạy bằng `python -m pytest tests`). Gồm ví dụ tay 8 điểm, kiểm tra metrics, bản kNN+MST so khớp bản n×n trên dữ liệu nhỏ, và kiểm tra tracking/data/plots.

---

## 4. Cấu trúc repository

```text
Clustering_Group14/
├── README.md
├── Report.pdf                 # Báo cáo cuối 
├── requirements.txt
├── paper/
│   └── paper.pdf              # Bài báo gốc
├── docs/                      # Ký hiệu, mục tiêu, ghi chú phân tích, bản nháp báo cáo
│   ├── notation.md            # Bảng ký hiệu chung (K05)
│   ├── targets.md             # Số liệu mục tiêu từ bài báo (K06)
│   ├── P01…P05, complexity.md # Tài liệu Phần A
│   ├── C05_du_lieu_lon.md, C06_doi_chieu.md
│   ├── T04_analysis.md        # Phân tích sai lệch
│   ├── sections.md            # Bản nháp mục báo cáo
│   └── minh_chung.png, tong_hop.pdf
├── figures/                   # Pipeline, decision graph, TGap, các tầng gộp, hình kết quả
├── notebooks/                 # Marimo (.py) và bản xuất Jupyter (.ipynb) cho Colab
│   ├── 01_synthetic.py / .ipynb
│   ├── 02_real_world.py / .ipynb
│   ├── 03_ablation.py / .ipynb
│   └── 04_new_dataset.py / .ipynb
├── src/
│   ├── torque.py              # Lõi: dựng cây gộp theo mass, cạnh (M, D, τ)
│   ├── torque_cut.py          # Cắt cạnh bất thường, tự chọn K, phát hiện nhiễu
│   ├── torque_large.py        # Bản dữ liệu lớn: kNN + MST (Borůvka)
│   ├── metrics.py             # ACC, NMI, ARI, Silhouette, DBI, CH
│   ├── data.py                # Tải, kiểm tra SHA-256, tiền xử lý
│   ├── plots.py               # Trực quan hóa
│   └── tracking.py            # Log W&B dùng chung
├── scripts/                   # benchmark_complexity, compare_shuttle_policies,
│                              # make_t09_figures, run_baselines
├── tests/                     # pytest
├── results/                   # CSV kết quả, results/runs/*.json (bản local của từng run)
└── data/raw/                  # Dữ liệu tải về (không commit)
```

---

## 5. Cài đặt môi trường

Yêu cầu: Python **3.11 trở lên**, Git, kết nối Internet (tải dataset và dùng W&B).

```bash
git clone https://github.com/TaVanDuc2005/Clustering_Group14.git
cd Clustering_Group14

# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Linux/macOS
python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 6. Chạy chương trình

### 6.1. Notebook marimo

```bash
marimo edit notebooks/01_synthetic.py     # chỉnh sửa
marimo run  notebooks/01_synthetic.py     # chạy

marimo run notebooks/02_real_world.py
marimo run notebooks/03_ablation.py
marimo run notebooks/04_new_dataset.py
```

### 6.2. Script hỗ trợ

```bash
python scripts/run_baselines.py --datasets flame unbalanced atom zoo --output results/baselines.csv
python scripts/benchmark_complexity.py
python scripts/compare_shuttle_policies.py
python scripts/make_t09_figures.py --dataset flame
```

### 6.3. Kiểm thử

```bash
python -m pytest tests
```

### 6.4. Xuất notebook sang Jupyter để chạy trên Colab

```bash
marimo export ipynb notebooks/01_synthetic.py   -o notebooks/01_synthetic.ipynb   --include-outputs
marimo export ipynb notebooks/02_real_world.py  -o notebooks/02_real_world.ipynb  --include-outputs
marimo export ipynb notebooks/03_ablation.py    -o notebooks/03_ablation.ipynb    --include-outputs
marimo export ipynb notebooks/04_new_dataset.py -o notebooks/04_new_dataset.ipynb --include-outputs
```

Lệnh export chạy notebook đến hết trước khi xuất, nên cũng là bước kiểm tra notebook chạy được từ đầu. Sau khi xuất, commit và push để các link Colab trỏ đúng bản mới nhất.

---

## 7. Dữ liệu thực nghiệm

### 7.1. Nguồn

Nhóm dùng bộ dữ liệu do tác giả bài báo công bố (tải ngày 18/12/2026):

- File: `ALLdatasets_txt.tar` ([Google Drive](https://drive.google.com/file/d/1cPz7KvnLCPx-j6nWOl-juOMTtIWlmW3Y/view))
- Repository tác giả: [JieYangBruce/TorqueClustering](https://github.com/JieYangBruce/TorqueClustering)
- Dataset mới (Iris): `sklearn.datasets.load_iris`, không cần tải.

### 7.2. Danh sách dataset

| Dataset | Tên trong `src/data.py` | Kích thước | Khoảng cách |
|---|---|---:|---|
| Highly overlapping | `highly_overlapping` | 5000 × 2 | Euclidean |
| FLAME | `flame` | 240 × 2 | Euclidean |
| Spectral-path | `spectral_path` | 312 × 2 | Euclidean |
| Unbalanced | `unbalanced` | 2000 × 2 | Euclidean |
| Noisy | `noisy` | 4000 × 2 | Euclidean |
| Heterogeneous geometric | `heterogeneous_geometric` | 400 × 2 | Euclidean |
| Multi-objective 1 | `multi_objective_1` | 1000 × 2 | Euclidean |
| Multi-objective 2 | `multi_objective_2` | 1000 × 2 | Euclidean |
| Multi-objective 3 | `multi_objective_3` | 1500 × 2 | Euclidean |
| Shuttle | `shuttle` | 58000 × 9 | Cosine |
| RNA-seq | `rna_seq` | 801 × 20531 | Cosine |
| Haberman | `haberman` | 306 × 3 | Cosine |
| Zoo | `zoo` | 101 × 16 | Cosine |
| Atom | `atom` | 800 × 3 | Euclidean |
| Soybean | `soybean` | 47 × 21 | Cosine |
| Cell-track | `cell_track` | 40 × 40 | Euclidean |
| CMU-PIE | `cmu_pie` | 2856 × 1024 | Cosine |

### 7.3. Tải và kiểm tra dữ liệu

```bash
python src/data.py                # liệt kê dataset và trạng thái file
python src/data.py flame zoo      # tải một số dataset
python src/data.py --all          # tải toàn bộ
```

Dữ liệu lưu ở `data/raw/`. `src/data.py` kiểm tra SHA-256 sau khi tải.

<details>
<summary>Bảng SHA-256 của từng dataset</summary>

| Dataset | SHA-256 |
|---|---|
| Highly overlapping | `6abb0f6d123a5eec223be723f056f1348a64cfd3237aeda0c3e10c8898f353a6` |
| FLAME | `69489598682d18b0c70aaef33b41e197689077bda1200415b72088a0b5687a94` |
| Spectral-path | `96a971495c5c0b4f772e449587f932f2b94af67b2ddd660c080b15d2e4218820` |
| Unbalanced | `8f73c7772dc4fa51fded1e5fb7bb511557cea125e18e17e83748b01c58cfe398` |
| Noisy | `2443593ffc96371f84dfbb265d9ee13efbecb2d8ea512b0f892d465dd33c8bdc` |
| Heterogeneous geometric | `db35b3f22ca1c706406ae9160480c04f99c405da639073bc8676d33a66e5fc0f` |
| Multi-objective 1 | `ec53b17fe2f51307197a820e72edbd05f7fa496dd61675c5e261484a003c1a62` |
| Multi-objective 2 | `318065c0d8e25d37bc02102acf9363e80c15c55ade10ca9e6c3063690ab1173e` |
| Multi-objective 3 | `ab3a00ff7972185c19a6abf509fc1302966665af0fc3298fa33d753746c4197f` |
| Shuttle | `a2d2682d3df0841ced5587a3067fe7137b2ef906e07581f984ecd07699b0fce5` |
| RNA-seq | `d325f25b64b885701b60419741b7dcb9d08d0f17d0fbb94fdf1910d7fc03fb82` |
| Haberman | `b4b7a32586a5668f9f4d6dc8be9d1bc8cd4822523affb1f6b5bfc350681ef3e2` |
| Zoo | `b831b790ff016d92afa732c41fc8e0ea6c5ea26ac223de50a7736d5816b910a5` |
| Atom | `a3fddceace2446c943a090c6460c177ffad08f0192dba9affaa0f643d9210367` |
| Soybean | `a93a695b96d0005272ea840cb70f24a9e7696e4f6798ddf3334ed746b54dc6a2` |
| Cell-track | `646ed5a3a91de9a1190823126af987981cf3b1df8dc9919f4043d98ba7d0ff10` |
| CMU-PIE | `0183bf99d12b270014433702692359c376a9bc2b49e081639ec46ef98f8eb2f9` |

</details>

---

## 8. Experiment tracking với W&B

| Thuộc tính | Giá trị |
|---|---|
| Entity | `hcmus-torque-clustering` |
| Project | `torque-clustering` |
| Workspace | [Mở project W&B](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering) |

Đăng nhập (mỗi thành viên dùng API key riêng, không commit key vào repo):

```bash
wandb login --host https://forge.coreweave.com
```

Quy ước log (chi tiết trong [`src/tracking.py`](src/tracking.py)):

| Mục | Quy ước |
|---|---|
| Tên run | `<notebook>__<dataset>__<method>__s<seed>` |
| Group | Tên notebook: `01_synthetic`, `02_real_world`, `03_ablation`, `04_new_dataset` |
| Tags | `[dataset, method]` |
| Config | notebook, dataset, method, seed, `params` (siêu tham số), phiên bản python/numpy/scipy/sklearn, git commit |
| Metric ngoài | `ext/acc`, `ext/nmi`, `ext/ari` (có nhãn thật) |
| Metric trong | `int/silhouette`, `int/dbi`, `int/ch` (không nhãn) |
| Khác | `n_clusters_pred`, `n_clusters_true`, `noise_fraction`, `runtime_sec` |
| Seed | Luôn gọi `set_seed(seed)` trước khi chạy; seed mặc định là 0 |

Nếu chưa cài hoặc tắt W&B (`WANDB_MODE=disabled`), code vẫn chạy và chỉ ghi JSON cục bộ vào `results/runs/`.

---

## 9. Quy trình tái lập

1. Kiểm tra phiên bản code và cấu hình.
2. Tải dataset bằng `src/data.py` và kiểm tra SHA-256.
3. Chạy notebook tương ứng (seed cố định, mặc định 0).
4. Metric được tính bằng `src/metrics.py` và log lên W&B.
5. Kết quả lưu vào `results/*.csv`, hình lưu vào `figures/`.
6. Đối chiếu với bài báo qua `results/compare.csv` và ghi nhận sai lệch trong `docs/T04_analysis.md`.

---

## 10. Quy trình làm việc với Git

1. Không push trực tiếp lên `main`. Mỗi người làm trên nhánh riêng và đưa vào `main` qua Pull Request có review.
2. `main` luôn ở trạng thái chạy được và là bản dùng để nộp.
3. Tiêu đề PR ghi mã task (ví dụ `T07`, `R02`, `N01`).
4. Mỗi người dùng tài khoản GitHub cá nhân để lịch sử đóng góp phản ánh đúng phân công.

Tên nhánh: `<type>/<tên>-<mô tả>`, chữ thường, không dấu, nối bằng dấu gạch ngang. Các `type`: `feat`, `fix`, `docs`, `test`, `refactor`, `exp`. Ví dụ: `feat/thanh-t07-baselines`, `exp/hy-t05-ablation`.

```bash
git checkout main && git pull origin main
git checkout -b feat/thanh-t07-baselines
git add <các file liên quan>
git commit -m "feat(T07): add clustering baselines"
git push -u origin feat/thanh-t07-baselines
```

Không đưa lên repo: `.venv/`, API key, cache, dữ liệu lớn, file kết quả không liên quan.

---

## 11. Báo cáo cuối cùng

Báo cáo theo mẫu IEEE conference, 10–15 trang nội dung chính (tài liệu tham khảo và phụ lục không tính), gồm 7 mục: Tóm tắt, Giới thiệu, Phương pháp, Phân tích phê bình, Thực nghiệm tái hiện, Kết luận, Tài liệu tham khảo (bài gốc và ít nhất 5 tài liệu liên quan). Hình và bảng có caption và được tham chiếu trong văn bản; công thức được đánh số. Hình trong báo cáo do nhóm tự vẽ lại hoặc tái tạo bằng code (xem `figures/`), không sao chép từ bài gốc.

File cuối cùng: `Report.pdf` đặt ở thư mục gốc, cùng cấp với README.