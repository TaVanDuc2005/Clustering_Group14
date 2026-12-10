# C05 – Torque Clustering cho dữ liệu lớn (kNN + MST)

Code: `src/torque_large.py`. Test: `tests/test_torque_large.py`.
Bản gốc `build_tree` (C03) dựng ma trận khoảng cách n × n, nên bộ nhớ O(n²): với 20 000 điểm đã cần khoảng 3,2 GB.
Bản C05 cho **cùng kết quả** nhưng chỉ cần bộ nhớ O(n·k).

## 1. Ý tưởng

Hai nhận xét (xem `docs/P03_quy_tac_gop.md`, mục 6c):

1. Cây gộp G của Torque Clustering là **cây khung nhỏ nhất (MST)** của đồ thị khoảng cách đầy đủ.
2. Ở bất kỳ tầng nào, cặp mẫu gần nhất giữa một cụm Γ và phần còn lại là cạnh nhỏ nhất cắt ngang lát cắt (Γ, V \ Γ).
   Theo tính chất lát cắt, cạnh đó **luôn thuộc MST**.

Từ đó, láng giềng gần nhất Γᴺ của mọi cụm, ở mọi tầng, tìm được chỉ bằng n − 1 cạnh MST.
Không cần xét lại mọi cặp điểm. Thuật toán có hai bước:

| Bước | Hàm | Cách làm | Chi phí |
|---|---|---|---|
| 1. Dựng MST chính xác | `mst_knn(X, k)` | Borůvka. Mỗi vòng, cạnh nhỏ nhất ra khỏi mỗi thành phần được tìm trong danh sách k láng giềng (KD-tree). Nếu chưa đủ chứng cứ thì tăng k (×4) và bỏ các điểm đã chắc chắn không cho cạnh tốt hơn. Quá 1024 láng giềng thì dựng KD-tree trên phần bù của thành phần. | Số vòng O(log n) |
| 2. Các tầng gộp | `build_tree_large(X, k, mass_rule)` | Như `build_tree` (Eq. 1–4), nhưng láng giềng của cụm i là cạnh MST nhỏ nhất đi ra khỏi i. | Mỗi tầng O(n log n), số tầng O(log n) |

**Chứng cứ đủ** cho một thành phần c: gọi d_k(p) là khoảng cách tới láng giềng thứ k của điểm p.
Nếu mọi láng giềng trong danh sách của p đều nằm trong c, thì mọi điểm ngoài c cách p ít nhất d_k(p).
Vì vậy, khi ứng viên tốt nhất của c không lớn hơn min d_k(p) của các điểm đó, ứng viên ấy chắc chắn là cạnh nhỏ nhất ra khỏi c.
Tham số `k` chỉ ảnh hưởng tốc độ, **không ảnh hưởng kết quả**.

## 2. Quy tắc hòa

Giống `build_tree` ([mở 3b] trong `notation.md`): khoảng cách nhỏ nhất, rồi cụm láng giềng có chỉ số nhỏ nhất, rồi cặp (p, q) nhỏ nhất theo thứ tự từ điển.
Khi mọi khoảng cách cặp đều khác nhau, kết quả **trùng hoàn toàn** với `build_tree`: cùng cạnh, M, D, tầng và thứ tự cạnh.
Khi có khoảng cách bằng nhau (ví dụ điểm trùng), MST có thể không duy nhất. Khi đó cặp (p, q) được lưu có thể khác, nhưng cây vẫn là MST.

## 3. Kiểm chứng

- 12 bộ dữ liệu ngẫu nhiên × `mass_rule` bật/tắt: cây giống hệt `build_tree`.
- k ∈ {1, 2, 7, 50, 1000}: cùng một cây.
- Nhánh KD-tree phần bù: ép chạy bằng cách hạ ngưỡng, vẫn cho cùng cây.
- Tổng độ dài MST khớp `scipy.sparse.csgraph.minimum_spanning_tree`.
- Nhãn cuối cùng (kể cả nhãn nhiễu) giống `torque_clustering` với `candidate` = `"all"` và `"layer>=1"`.

## 4. Thời gian chạy

Dữ liệu: `make_blobs(n, centers=5)`, 2 chiều, một luồng Python, cùng máy. Thời gian chỉ tính bước dựng cây.

| n | `build_tree` (n × n) | `build_tree_large` (k = 10) | Số tầng |
|---:|---:|---:|---:|
| 1 000 | 0,11 s | 0,03 s | 7 |
| 2 000 | 0,42 s | 0,06 s | 10 |
| 5 000 | 2,05 s | 0,14 s | 8 |
| 20 000 | (cần ~3,2 GB) | 0,77 s | 13 |
| 100 000 | – | 3,98 s | 13 |
| 300 000 | – | 15,3 s | 15 |
| 1 000 000 | – | 59,7 s | 16 |

Bước cắt `torque_cut` (C04) đã chạy trên n − 1 cạnh nên không cần sửa.
Trong lúc làm C05, `noise_labels` (C03) được viết lại dạng vector hóa. Bản cũ lặp theo từng cụm nên tốn O(K·n), rất chậm khi lỗi đuôi TSCL làm K ≈ n.

## 5. Giới hạn

- KD-tree hiệu quả với số chiều thấp đến trung bình (khoảng ≤ 20). Với dữ liệu nhiều chiều (ảnh, embedding), nên giảm chiều trước (PCA), hoặc chấp nhận chạy chậm hơn. Kết quả vẫn chính xác.
- Chỉ hỗ trợ khoảng cách Euclid. Đầu vào là ma trận khoảng cách thì dùng `build_tree(dist=...)`.
- Dữ liệu gồm nhiều cụm lớn cách xa nhau làm các vòng Borůvka cuối phải dựng KD-tree phần bù. Mỗi lần tốn O(n log n), nhưng chỉ có vài thành phần ở các vòng đó.
