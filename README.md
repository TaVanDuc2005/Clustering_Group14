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

| Notebook | Nội dung | Việc | Molab / Colab | W&B |
|----------|----------|------|-------|-----|
| [01_synthetic.py](notebooks/01_synthetic.py) | Tái hiện kết quả chính trên dữ liệu tổng hợp 2D (+ baseline) | T01, T07 | _TODO_ | _TODO_ |
| [02_real_world.py](notebooks/02_real_world.py) | Tái hiện kết quả chính trên dữ liệu thực / dữ liệu lớn | T02 | _TODO_ | _TODO_ |
| [03_ablation.py](notebooks/03_ablation.py) | Ablation study tự thiết kế | T05 | _TODO_ | _TODO_ |
| [04_new_dataset.py](notebooks/04_new_dataset.py) | Áp dụng trên dataset ngoài bài báo | T06 | _TODO_ | _TODO_ |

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
│   ├── torque.py           # Cài đặt Torque Clustering (tự viết)
│   ├── metrics.py          # ACC (Hungarian), NMI, ARI, Silhouette, DBI, CH
│   ├── data.py             # Tải & tiền xử lý dữ liệu
│   ├── plots.py            # Toàn bộ code vẽ hình (gom một chỗ)
│   └── tracking.py         # Hàm log W&B dùng chung
├── tests/                  # Kiểm thử đúng đắn
├── results/                # compare.csv, bảng kết quả
└── data/                   # Dữ liệu nhỏ; dữ liệu lớn để trên HF/Kaggle
```

## 4. Cài đặt & chạy

Yêu cầu Python **3.9+**.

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

| Dataset | Phiên bản | Nguồn | SHA-256 (nếu dùng bản backup) |
|---------|-----------|-------|-------------------------------|
| … | … | … | … |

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