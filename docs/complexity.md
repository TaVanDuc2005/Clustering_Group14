# P06 – Phân tích độ phức tạp của Torque Clustering

## 1. Ký hiệu

Gọi `n` là số mẫu, `d` là số chiều và `h` là số tầng gộp.

## 2. Torque bản ma trận đầy đủ

`build_tree()` tạo ma trận khoảng cách đầy đủ bằng khoảng cách Euclid.

- Tạo ma trận khoảng cách: `O(n²d)`.
- Bộ nhớ cho ma trận khoảng cách: `O(n²)`.
- Tìm láng giềng trong một tầng: tối đa `O(n²)`.
- Quá trình gộp qua `h` tầng: `O(hn²)`.
- Sắp xếp và cắt `n - 1` cạnh: `O(n log n)`.

Vì vậy:

\[
T_{\mathrm{dense}} = O(n^2d + hn^2)
\]

\[
S_{\mathrm{dense}} = O(n^2 + nd)
\]

Ma trận khoảng cách là giới hạn chính. Với số thực 64-bit, riêng ma trận
`n × n` cần xấp xỉ `8n²` byte.

## 3. Torque kNN + MST

`build_tree_large()` không lưu ma trận khoảng cách đầy đủ.

- Tìm láng giềng bằng KD-tree: thường gần `O(n log n)` ở số chiều thấp.
- Dựng MST bằng Borůvka: thường gần `O(n log n)` với `k` và `d` cố định.
- Xử lý một tầng gộp: `O(n log n)`.
- Xử lý toàn bộ `h` tầng: `O(hn log n)`.
- Bộ nhớ danh sách kNN và MST: `O(nk + nd)`.

Do đó:

\[
T_{\mathrm{large}} = O(n\log n + hn\log n)
\]

\[
S_{\mathrm{large}} = O(nk + nd)
\]

Không nên khẳng định bản large luôn có thời gian `O(n log n)`, vì số tầng
`h` phụ thuộc vào dữ liệu.

## 4. So sánh với phương pháp khác

| Phương pháp | Thời gian thường gặp | Bộ nhớ |
|---|---:|---:|
| Torque dense | `O(n²d + hn²)` | `O(n²)` |
| Torque kNN + MST | `O(hn log n)` ở số chiều thấp | `O(nk + nd)` |
| HAC bản dense | khoảng `O(n²)` đến `O(n³)` | `O(n²)` |
| DPC với khoảng cách đầy đủ | `O(n²d)` | `O(n²)` |
| FINCH | phụ thuộc bước tìm láng giềng | thường thấp hơn bản dense |

Các cận của DPC và FINCH phụ thuộc cách cài đặt cụ thể.

## 5. Yếu tố ảnh hưởng thực tế

Bản kNN + MST thường tiết kiệm bộ nhớ rõ rệt, nhưng có thể chậm hơn khi:

- số chiều lớn;
- KD-tree phải truy vấn phần bù của cụm;
- các cụm lớn nằm cách xa nhau;
- dữ liệu có nhiều khoảng cách bằng nhau;
- số tầng gộp `h` tăng.

Kết quả benchmark phụ thuộc máy chạy, phiên bản thư viện,
giá trị `k`, seed và cách sinh dữ liệu. Vì vậy số đo thực tế chỉ dùng để
minh họa, không thay thế cho phân tích cận lý thuyết.

## 6. Nguồn

- [Yang & Lin, IEEE TPAMI 2025](../paper/paper.pdf)
- [C05 – Dữ liệu lớn](C05_du_lieu_lon.md)
- [Quy tắc gộp và ký hiệu](P03_quy_tac_gop.md)

## 7. Benchmark thực tế

### Cấu hình

- Hệ điều hành: macOS
- Python: 3.12.6
- Dữ liệu: `make_blobs`, 5 cụm, 2 chiều, `cluster_std=1.0`
- Seed: 0
- Bản large: `k=10`
- Mỗi cấu hình chạy một lần
- Thời gian chỉ tính bước dựng cây, chưa tính bước đánh giá metric

### Kết quả

| n | Torque dense (giây) | Torque kNN + MST (giây) | Số tầng |
|---:|---:|---:|---:|
| 500 | 0,011865 | 0,005315 | 7 |
| 1.000 | 0,034284 | 0,011812 | 7 |
| 2.000 | 0,161486 | 0,024250 | 10 |
| 5.000 | 0,746656 | 0,082519 | 8 |
| 10.000 | Không chạy | 0,218821 | 10 |
| 20.000 | Không chạy | 0,459995 | 13 |

Cả hai bản đều tạo đúng `n - 1` cạnh. Trên dữ liệu hai chiều này,
bản kNN + MST nhanh hơn bản dense. Ưu thế rõ hơn khi số điểm tăng:
ở `n = 5.000`, thời gian đo được của bản large thấp hơn bản dense
khoảng chín lần.

Bản dense không được chạy ở `n = 10.000` và `n = 20.000` trong benchmark
này vì cần ma trận khoảng cách đầy đủ và có nguy cơ sử dụng nhiều bộ nhớ.
Điều này phù hợp với phân tích lý thuyết: bộ nhớ của bản dense tăng theo
`O(n²)`, còn bản large không cần lưu ma trận `n × n`.

Các số đo trên là kết quả của một lần chạy trên một máy cụ thể. Chúng
không phải cận lý thuyết và có thể thay đổi theo phần cứng, phiên bản
thư viện, tải hệ thống và cách cài đặt.
