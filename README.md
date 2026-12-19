# Clustering_Group14 — Torque Clustering

Đồ án **Phân cụm và ứng dụng** (môn Khai thác dữ liệu) — đọc hiểu, phân tích phản biện và tái hiện thực nghiệm bài báo:

> J. Yang and C.-T. Lin, "Autonomous Clustering by Fast Find of Mass and Distance Peaks," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 47, no. 7, pp. 5336–5349, Jul. 2025.
> DOI: [10.1109/TPAMI.2025.3535743](https://doi.org/10.1109/TPAMI.2025.3535743) · IEEE Xplore: <https://ieeexplore.ieee.org/document/10856563>
> Bản PDF: [paper/paper.pdf](paper/paper.pdf)

Đề bài: <https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/>

---

## 1. Bảng phân công chi tiết : [Google Sheets](https://docs.google.com/spreadsheets/d/1hzCylivZSoYmuvM_RlLTVG6plnTh6Z7hcSPnMBZSn0s/edit?usp=sharing)

## 2. Liên kết nộp bài

| Hạng mục | Link |
|----------|------|
| Báo cáo | [Report.pdf](Report.pdf) |
| W&B project (public) | [hcmus-torque-clustering/torque-clustering](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering) |

> **Nền tảng notebook:** Theo xác nhận từ giảng viên ngày 06/12, do Molab có waitlist và nhóm chưa được cấp tài khoản kịp thời hạn, nhóm sử dụng Google Colab thay cho Molab. Các notebook được xuất từ Marimo sang định dạng `.ipynb` và liên kết công khai trong bảng dưới đây.

| Notebook | Nội dung | Việc | Colab | W&B |
|---|---|---|---|---|
| [01_synthetic.py](notebooks/01_synthetic.py) | 9 bộ dữ liệu tổng hợp 2D | T01 | [Mở trên Colab](https://colab.research.google.com/github/TaVanDuc2005/Clustering_Group14/blob/main/notebooks/01_synthetic.ipynb) | [W&B T01](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering/groups/01_synthetic) |
| [02_real_world.py](notebooks/02_real_world.py) | 8 bộ dữ liệu thực | T02 | [Mở trên Colab](https://colab.research.google.com/github/TaVanDuc2005/Clustering_Group14/blob/main/notebooks/02_real_world.ipynb) | [W&B T02](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering/groups/02_real_world) |
| [03_ablation.py](notebooks/03_ablation.py) | Ablation study | T05 | [Mở trên Colab](https://colab.research.google.com/github/TaVanDuc2005/Clustering_Group14/blob/main/notebooks/03_ablation.ipynb) | [W&B T05](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering/groups/03_ablation) |
| [04_new_dataset.py](notebooks/04_new_dataset.py) | Dataset mới: Iris | T06 | [Mở trên Colab](https://colab.research.google.com/github/TaVanDuc2005/Clustering_Group14/blob/main/notebooks/04_new_dataset.ipynb) | [W&B T06](https://forge.coreweave.com/wandb/hcmus-torque-clustering/torque-clustering/groups/04_new_dataset) |


## 3. Cấu trúc thư mục

```
Clustering_Group14/
├── README.md
├── Report.pdf              # Báo cáo IEEE format (đặt cạnh README khi nộp)
├── requirements.txt
├── paper/paper.pdf         # Bài báo gốc
├── docs/                   # notation.md, targets.md, minh chứng tạp chí, ghi chú phần A
├── figures/                # Hình tự vẽ / tự sinh cho báo cáo
├── notebooks/              # marimo notebooks (mỗi thực nghiệm 1 file .py) + bản .ipynb xuất cho Colab
├── src/
│   ├── torque.py           # Cài đặt Torque Clustering (tự viết): dựng cây gộp
│   ├── torque_cut.py       # Cắt kết nối bất thường, tự chọn số cụm, tìm nhiễu
│   ├── torque_large.py     # Bản cho dữ liệu lớn (kNN + MST)
│   ├── metrics.py          # ACC (Hungarian), NMI, ARI, Silhouette, DBI, CH
│   ├── data.py             # Tải & tiền xử lý dữ liệu
│   ├── plots.py            # Toàn bộ code vẽ hình (gom một chỗ)
│   └── tracking.py         # Hàm log W&B dùng chung
├── tests/                  # Kiểm thử đúng đắn
├── results/                # compare.csv, bảng kết quả
└── data/                   # Dữ liệu nhỏ; dữ liệu lớn để trên HF/Kaggle
```

## 4. Cài đặt & chạy

Yêu cầu Python **3.11+**.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

wandb login                              # một lần, mỗi người dùng key riêng
# Log vào project chung: entity="hcmus-torque-clustering", project="torque-clustering"
marimo edit notebooks/01_synthetic.py    # chỉnh sửa
marimo run  notebooks/01_synthetic.py    # chạy
```

### Đăng notebook (Molab hoặc Colab)

Molab đang có waitlist; thầy cho phép nhóm chưa có tài khoản dùng **Colab** thay thế. Notebook **vẫn viết bằng marimo** (`.py`), chỉ đổi nơi đăng.

- **Molab (thử trước):** link xem từ GitHub, thay `github.com` bằng `molab.marimo.io/github` trong link file notebook. Cần thử với một notebook nhỏ xem có mở được khi không có tài khoản không.
- **Colab (dự phòng):** xuất sang `.ipynb` kèm kết quả rồi mở bằng Colab:

  ```bash
  marimo export ipynb notebooks/01_synthetic.py -o notebooks/01_synthetic.ipynb --include-outputs
  ```

  Lệnh này chạy notebook đến hết rồi mới xuất, nên cũng là bước kiểm tra notebook chạy trọn vẹn từ trạng thái sạch.

### Lưu ý thư viện

Đề chỉ cho phép numpy, scipy, scikit-learn, torch/tensorflow, networkx. **matplotlib** và **pandas** đang chờ thầy xác nhận (đã có bạn hỏi trên kênh lớp). Trong lúc chờ: mọi code vẽ hình đặt trong `src/plots.py`, notebook chỉ gọi hàm từ đó, để nếu không được dùng thì chỉ sửa một file.

## 5. Dữ liệu

Nguồn: dữ liệu do tác giả bài báo công bố, file `ALLdatasets_txt.tar` trên [Google Drive](https://drive.google.com/file/d/1cPz7KvnLCPx-j6nWOl-juOMTtIWlmW3Y/view) (link trong README của [JieYangBruce/TorqueClustering](https://github.com/JieYangBruce/TorqueClustering)), bản tải ngày 18/12/2026.

| Dataset | Tên trong `src/data.py` | Kích thước | Khoảng cách | SHA-256 |
|---------|-------------------------|-----------:|-------------|---------|
| Highly overlapping | `highly_overlapping` | 5000 × 2 | euclidean | `6abb0f6d123a5eec223be723f056f1348a64cfd3237aeda0c3e10c8898f353a6` |
| FLAME | `flame` | 240 × 2 | euclidean | `69489598682d18b0c70aaef33b41e197689077bda1200415b72088a0b5687a94` |
| Spectral-path | `spectral_path` | 312 × 2 | euclidean | `96a971495c5c0b4f772e449587f932f2b94af67b2ddd660c080b15d2e4218820` |
| Unbalanced | `unbalanced` | 2000 × 2 | euclidean | `8f73c7772dc4fa51fded1e5fb7bb511557cea125e18e17e83748b01c58cfe398` |
| Noisy | `noisy` | 4000 × 2 | euclidean | `2443593ffc96371f84dfbb265d9ee13efbecb2d8ea512b0f892d465dd33c8bdc` |
| Heterogeneous geometric | `heterogeneous_geometric` | 400 × 2 | euclidean | `db35b3f22ca1c706406ae9160480c04f99c405da639073bc8676d33a66e5fc0f` |
| Multi-objective 1 | `multi_objective_1` | 1000 × 2 | euclidean | `ec53b17fe2f51307197a820e72edbd05f7fa496dd61675c5e261484a003c1a62` |
| Multi-objective 2 | `multi_objective_2` | 1000 × 2 | euclidean | `318065c0d8e25d37bc02102acf9363e80c15c55ade10ca9e6c3063690ab1173e` |
| Multi-objective 3 | `multi_objective_3` | 1500 × 2 | euclidean | `ab3a00ff7972185c19a6abf509fc1302966665af0fc3298fa33d753746c4197f` |
| Shuttle | `shuttle` | 58000 × 9 | cosine | `a2d2682d3df0841ced5587a3067fe7137b2ef906e07581f984ecd07699b0fce5` |
| RNA-seq | `rna_seq` | 801 × 20531 | cosine | `d325f25b64b885701b60419741b7dcb9d08d0f17d0fbb94fdf1910d7fc03fb82` |
| Haberman | `haberman` | 306 × 3 | cosine | `b4b7a32586a5668f9f4d6dc8be9d1bc8cd4822523affb1f6b5bfc350681ef3e2` |
| Zoo | `zoo` | 101 × 16 | cosine | `b831b790ff016d92afa732c41fc8e0ea6c5ea26ac223de50a7736d5816b910a5` |
| Atom | `atom` | 800 × 3 | euclidean | `a3fddceace2446c943a090c6460c177ffad08f0192dba9affaa0f643d9210367` |
| Soybean | `soybean` | 47 × 21 | cosine | `a93a695b96d0005272ea840cb70f24a9e7696e4f6798ddf3334ed746b54dc6a2` |
| Cell-track | `cell_track` | 40 × 40 | euclidean | `646ed5a3a91de9a1190823126af987981cf3b1df8dc9919f4043d98ba7d0ff10` |
| CMU-PIE | `cmu_pie` | 2856 × 1024 | cosine | `0183bf99d12b270014433702692359c376a9bc2b49e081639ec46ef98f8eb2f9` |

```bash
python src/data.py                 # liệt kê dataset và file nào đã có
python src/data.py flame zoo       # tải vài bộ
python src/data.py --all           # tải cả 17 bộ (khoảng 116 MB) vào data/raw/
```

Notebook tự tải và chuẩn bị dữ liệu (code trong notebook hoặc `src/data.py`). **Không commit file dữ liệu lớn** (> vài MB) vào repo.

---

## 6. Quy trình làm việc với Git

### 6.1 Nguyên tắc chung

- **Không ai push trực tiếp lên `main`.** Mọi thay đổi đi qua **nhánh riêng → Pull Request (PR) → review → merge**.
- `main` luôn ở trạng thái **chạy được**: đây là bản sẽ nộp.
- Mỗi nhánh làm **một việc nhỏ, rõ ràng**; PR càng nhỏ càng dễ review. Ghi ID công việc (vd. `C03`) trong tiêu đề PR.
- Lịch sử commit/PR là bằng chứng đóng góp của từng thành viên, nên hãy commit bằng tài khoản GitHub của chính mình.

### 6.2 Đặt tên nhánh

Cú pháp: `<loại>/<tên-ngắn>-<mô-tả>` (chữ thường, không dấu, nối bằng `-`)