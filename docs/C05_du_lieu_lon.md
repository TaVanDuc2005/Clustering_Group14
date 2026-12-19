# C05 – Torque Clustering cho dữ liệu lớn (kNN + MST)

Code: `src/torque_large.py`. Test: `tests/test_torque_large.py`.
Bản gốc `build_tree` (C03) dựng ma trận khoảng cách n × n, nên bộ nhớ O(n²): với 20 000 điểm đã cần khoảng 3,2 GB.
Bản C05 không dựng ma trận đó. Kết quả **trùng `build_tree` khi mọi khoảng cách cặp đều khác nhau**; khi có khoảng cách bằng nhau thì **có thể khác** (mục 2).

## 1. Ý tưởng

Hai nhận xét (xem `docs/P03_quy_tac_gop.md`, mục 6c):

1. Cây gộp G của Torque Clustering là **cây khung nhỏ nhất (MST)** của đồ thị khoảng cách đầy đủ.
2. Ở bất kỳ tầng nào, cặp mẫu gần nhất giữa một cụm Γ và phần còn lại là cạnh nhỏ nhất cắt ngang lát cắt (Γ, V \ Γ).
   Theo tính chất lát cắt, cạnh đó **thuộc MST** khi các khoảng cách đôi một khác nhau. Khi có hòa, MST luôn chứa một cạnh có cùng độ dài nhỏ nhất đó, nhưng có thể là cạnh khác (mục 2).

Từ đó, láng giềng gần nhất Γᴺ của mọi cụm, ở mọi tầng, tìm được chỉ bằng n − 1 cạnh MST.
Không cần xét lại mọi cặp điểm. Thuật toán có hai bước:

| Bước | Hàm | Cách làm | Chi phí |
|---|---|---|---|
| 1. Dựng MST chính xác | `mst_knn(X, k)` | Borůvka. Mỗi vòng, cạnh nhỏ nhất ra khỏi mỗi thành phần được tìm trong danh sách k láng giềng (KD-tree). Nếu chưa đủ chứng cứ thì tăng k (×4) và bỏ các điểm đã chắc chắn không cho cạnh tốt hơn. Quá 1024 láng giềng thì dựng KD-tree trên phần bù của thành phần. | Số vòng O(log n); danh sách kNN tốn bộ nhớ O(n·k) |
| 2. Các tầng gộp | `build_tree_large(X, k, mass_rule)` | Như `build_tree` (Eq. 1–4), nhưng láng giềng của cụm i là cạnh MST nhỏ nhất đi ra khỏi i. | Mỗi tầng O(n log n); đo được 7–16 tầng (mục 4) |

**Chứng cứ đủ** cho một thành phần c: gọi d_k(p) là khoảng cách tới láng giềng thứ k của điểm p.
Nếu mọi láng giềng trong danh sách của p đều nằm trong c, thì mọi điểm ngoài c cách p ít nhất d_k(p).
Vì vậy, khi ứng viên tốt nhất của c không lớn hơn min d_k(p) của các điểm đó, ứng viên ấy chắc chắn là cạnh nhỏ nhất ra khỏi c.
Tham số `k` chỉ ảnh hưởng tốc độ, không ảnh hưởng kết quả.

## 2. Khi có khoảng cách bằng nhau

Quy tắc chọn giống `build_tree` ([mở 3b] trong `notation.md`): khoảng cách nhỏ nhất, rồi cụm láng giềng có chỉ số nhỏ nhất, rồi cặp (p, q) nhỏ nhất theo thứ tự từ điển.
"Bằng nhau" ở đây tính sau khi làm tròn theo bước khoảng 1,5e-11 (nhân với cỡ dữ liệu), để sai số làm tròn của từng máy không ảnh hưởng tới lựa chọn. MST cũng được chọn theo thứ tự (khoảng cách đã làm tròn, chỉ số nhỏ, chỉ số lớn), nên là duy nhất; đã so với Kruskal vét cạn trên 60 bộ dữ liệu có và không có hòa, với 4 giá trị `k`, đều trùng.
`build_tree` (bản ma trận) vẫn so khoảng cách đúng bằng từng bit.
Bản lớn chỉ thấy các cạnh MST, nên **tập láng giềng hòa nhỏ hơn** và cụm được chọn có thể khác. Từ đó thứ tự gộp, M, số cụm và nhãn đều có thể khác.
Điều không đổi: cây luôn là cây khung, và tập độ dài cạnh (nên cả tổng độ dài) giống `build_tree`.

| Dữ liệu | `build_tree` so với `build_tree_large` (chính sách `"paper"`) |
|---|---|
| Lưới 20 × 20 | 399 cụm ở cả hai bản, cùng nhãn |
| `make_blobs` 300 điểm, 3 tâm, `std=0.8`, làm tròn số nguyên, seed 0–9 | Số cụm khác ở 2/10 seed; ARI giữa hai bản thấp nhất 0,087 |
| 40 điểm ngẫu nhiên, mỗi điểm lặp 2, 3 hoặc 10 lần | M và D giống nhau |
| Iris (150 × 4), Digits (1 797 × 64) của sklearn | Cây và M khác nhau, nhưng nhãn cuối cùng giống nhau |

**Hệ quả cho thực nghiệm:** dữ liệu số nguyên, dạng lưới hoặc đã làm tròn dễ gặp trường hợp này.
Trong cùng một thí nghiệm (T01, T05), chỉ dùng **một** bản cài đặt cho mọi biến thể, và ghi rõ dùng bản nào trong báo cáo (T04).

## 3. Kiểm chứng

- 12 bộ dữ liệu ngẫu nhiên (không có hòa) × `mass_rule` bật/tắt: cây giống hệt `build_tree`.
- k ∈ {1, 2, 7, 50, 1000}: cùng một cây.
- Nhánh KD-tree phần bù: chạy với ngưỡng thật (hai cụm 1 500 điểm cách xa) và với ngưỡng hạ thấp, đều cho cùng cây. Đổi kích thước khối truy vấn cũng cho cùng cây.
- Dữ liệu có hòa (lưới, blobs làm tròn): cây khung hợp lệ, cùng tập độ dài cạnh với `build_tree`. Điểm trùng × 2, 3, 10: M và D cũng giống.
- Tổng độ dài MST khớp `scipy.sparse.csgraph.minimum_spanning_tree`.
- Nhãn cuối cùng (kể cả nhãn nhiễu) giống `torque_clustering` với `candidate` = `"all"`, `"layer>=1"` và `cut_policy` = `"paper"`, `"p7a"`, `"p7b"`.

## 4. Thời gian và bộ nhớ

Cấu hình: `make_blobs(n, centers=5, cluster_std=std, random_state=0)`, 2 chiều, `k=10`, chỉ tính bước dựng cây, mỗi ô chạy một lần.
Máy: Windows 11, CPU Intel 16 luồng, RAM 16 GB. Một phần truy vấn KD-tree chạy đa luồng (`workers=-1`).
RAM là phần tăng thêm ở đỉnh so với trước khi gọi hàm, lấy mẫu mỗi 5 ms. Số liệu trên máy khác sẽ khác.

| n | `build_tree`, std 1,0 | `build_tree_large`, std 1,0 | `build_tree_large`, std 0,5 | Số tầng (std 1,0 / 0,5) |
|---:|---:|---:|---:|---:|
| 1 000 | 0,08 s | 0,03 s | 0,06 s | 7 / 7 |
| 2 000 | 0,37 s | 0,05 s | 0,10 s | 10 / 8 |
| 5 000 | 1,65 s; 290 MB | 0,15 s; 10 MB | 0,56 s; 27 MB | 8 / 9 |
| 20 000 | – | 0,70 s; 49 MB | 1,61 s; 49 MB | 13 / 12 |
| 50 000 | – | 1,79 s; 83 MB | 4,24 s; 80 MB | 12 / 13 |
| 100 000 | – | 3,84 s; 102 MB | 15,1 s; 106 MB | 13 / 13 |
| 200 000 | – | 10,1 s; 146 MB | 39,1 s; 152 MB | 15 / 14 |
| 300 000 | – | 15,0 s; 184 MB | 35,4 s; 183 MB | 15 / 14 |
| 1 000 000 | – | 62,8 s; 479 MB | chưa đo | 16 / – |

Bảng đo trước khi đổi cách xử lý hòa ở PR #16. Đo lại sau khi đổi: 50 000 điểm mất 1,1 s (std 1,0) và 2,8 s (std 0,5), 200 000 điểm mất 5,5 s (std 1,0), tức không chậm hơn.

Cụm càng chặt và xa nhau thì càng chậm: nhiều điểm nằm sâu trong thành phần phải hỏi lại với số láng giềng tăng 40 → 160 → 640.
Các lượt hỏi lại được chia khối (tối đa 2 triệu phần tử mỗi khối) để giới hạn RAM. Trước khi chia khối, 200 000 điểm, 4 tâm, `std=0.5` tăng thêm 1,8 GB; sau khi chia còn 0,15 GB, cây không đổi.

Bước cắt `torque_cut` (C04) đã chạy trên n − 1 cạnh nên không cần sửa.
Trong lúc làm C05, `noise_labels` (C03) được viết lại dạng vector hóa. Bản cũ lặp theo từng cụm nên tốn O(K·n), rất chậm khi lỗi đuôi TSCL làm K ≈ n.

## 5. Giới hạn

- Chậm dần khi số chiều tăng, vì KD-tree kém hiệu quả ở nhiều chiều. Bảng dưới dùng `make_blobs(n, n_features=d, centers=5, random_state=0)`, `k=10`, mỗi ô chạy một lần:

  | n | d = 2 | 10 | 20 | 50 | 200 |
  |---:|---:|---:|---:|---:|---:|
  | 5 000 | 0,1 s | 1,9 s | 2,1 s | 2,9 s | 11,5 s |
  | 20 000 | 0,5 s | 5,2 s | 14,0 s | 27,1 s | 258 s |

  Với ảnh hoặc embedding lớn (T02), cần tính trước thời gian chạy. Giảm chiều (PCA) giúp nhanh hơn nhưng làm đổi khoảng cách, nên đổi cả kết quả: phải ghi rõ nếu dùng.
- Chỉ hỗ trợ khoảng cách Euclid và cosine (mục 6). Đầu vào là ma trận khoảng cách thì dùng `build_tree(dist=...)`.
- Dữ liệu gồm nhiều cụm lớn cách xa nhau làm các vòng Borůvka cuối phải dựng KD-tree phần bù. Mỗi lần dựng tốn O(n log n).

## 6. Khoảng cách cosine

`build_tree_large(X, metric="cosine")` và `torque_clustering_large(X, metric="cosine")` chuẩn hóa mỗi dòng về độ dài 1 rồi dựng MST Euclid như cũ.
Với vector đơn vị, d_cos(x, y) = 1 − cos(x, y) = ‖x − y‖² / 2. Đây là hàm tăng của khoảng cách Euclid, nên MST và láng giềng gần nhất không đổi; chỉ cần đổi độ dài cạnh trước khi tính D (Eq. 4).
Dòng toàn số 0 không có hướng nên báo lỗi.

**Đối chiếu với bản ma trận** `torque_clustering(dist=cdist(X, X, "cosine"))`, `candidate="layer>=1"`, `cut_policy="paper"`:

- 8 bộ ngẫu nhiên × `mass_rule` bật/tắt: cùng một cây.
- Haberman, Zoo, Soybean, CMU-PIE, RNA-seq: cùng nhãn (ARI = 1), cùng tập D và τ (sai số tương đối dưới 1e-6).
- Shuttle (58 000 điểm) chạy khoảng 30–40 giây; bản ma trận cần khoảng 27 GB nên không đối chiếu được.

Bộ ít điểm nhưng nhiều chiều (RNA-seq 801 × 20 531, CMU-PIE 2 856 × 1 024) nên dùng bản ma trận: bản này mất khoảng 20–60 giây vì KD-tree kém hiệu quả.

### Shuttle phụ thuộc thứ tự dòng

Shuttle có khoảng cách bằng nhau (0,44% số điểm có hai láng giềng gần nhất cách đều), nên phải chọn một trong các láng giềng đó. Bài báo không nói chọn thế nào.

**Trước khi sửa (PR #16)**, sai số làm tròn cỡ 1e-16 quyết định việc chọn này, nên cùng thứ tự dòng mà mỗi máy ra một kết quả: Windows ra K = 7, máy macOS của Hy ra K = 4 (đúng số của bài).
Trên cùng một máy Windows, 8 cách tính tương đương về toán học cũng cho 4 lần K = 7 và 4 lần K = 3.

**Sau khi sửa**, các khoảng cách lệch nhau dưới khoảng 1,5e-11 (nhân với cỡ dữ liệu) được coi là bằng nhau, rồi chọn theo chỉ số nhỏ nhất (mục 2). Cả 8 cách tính trên cho cùng một cây và cùng nhãn.
Cách làm này được chọn trước khi biết nó ra K bao nhiêu.

Đảo thứ tự dòng vẫn làm đổi chỉ số, nên vẫn đổi kết quả. 12 lần chạy (thứ tự gốc và 11 lần đảo, seed 0–10), `candidate="layer>=1"`:

| `cut_policy` | K = 3 (NMI 0,5564 / ACC 0,9057) | K = 4 (0,6389 / 0,9063, **đúng số của bài**) | K = 7 (0,5165 / 0,8252) |
|---|---:|---:|---:|
| `"paper"` | 9 (thứ tự gốc, seed 0, 1, 2, 4, 5, 6, 7, 10) | 0 | 3 (seed 3, 8, 9) |
| `"p7a"` | 10 (thứ tự gốc, seed 0, 1, 2, 4, 5, 6, 7, 9, 10) | 2 (seed 3, 8) | 0 |

Với `candidate="all"`, hai dòng trên không đổi.

Cách hiểu và cách dùng:

- Số của bài (K = 4) đạt được với đúng dữ liệu này, nên sai lệch ở Shuttle có thể do cách xử lý hòa khác nhau. Chưa xác nhận được vì chưa chạy code gốc (C06).
- Bảng chính (T02) dùng **thứ tự dòng gốc**. Không chọn seed hay máy cho ra số giống bài; báo cáo nên ghi thêm khoảng dao động ở bảng trên.
- Haberman, Zoo và Soybean cho cùng kết quả ở cả 200 lần đảo dòng (bản ma trận), nên sai lệch ở Haberman và Zoo **không** do thứ tự dòng.
