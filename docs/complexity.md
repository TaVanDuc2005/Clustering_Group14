# P06 – Phân tích độ phức tạp của Torque Clustering

## 1. Ký hiệu

Gọi `n` là số mẫu, `d` là số chiều, `h` là số tầng gộp, `m` là số vòng
lặp gộp và `l` là số láng giềng được xét.

## 2. Torque bản ma trận đầy đủ

`build_tree()` tạo ma trận khoảng cách đầy đủ bằng khoảng cách Euclid.

- Tạo ma trận khoảng cách: `O(n²d)`.
- Bộ nhớ cho ma trận khoảng cách: `O(n²)`.
- Tìm láng giềng trong một tầng: tối đa `O(n²)`.
- Quá trình gộp qua `h` tầng: `O(hn²)`.
- Sắp xếp và cắt `n - 1` cạnh: `O(n log n)`.

Vì vậy, với implementation hiện tại của nhóm:

$$
T_{\mathrm{dense}} = O(n^2d + hn^2)
$$

$$
S_{\mathrm{dense}} = O(n^2 + nd)
$$

Ma trận khoảng cách là giới hạn chính. Với số thực 64-bit, riêng ma trận
`n × n` cần xấp xỉ `8n²` byte.

### 2.1. Đối chiếu với phân tích trong bài báo

Trong mục 2.6, bài báo đưa ra cận cho trường hợp đầu vào là ma trận khoảng
cách:

$$
O(n^2) + O(n\log n) + O((4m+11)n) + O((m-1)l^2)
$$

Với phương pháp tìm láng giềng gần đúng, bài báo nêu:

$$
O(n\log n) + O((4m+11)n) + O(ml\log l)
$$

Các công thức trên của bài báo tách riêng chi phí xử lý ma trận khoảng cách.
Khi đầu vào là dữ liệu đặc trưng `X` có `d` chiều, nhóm cộng thêm chi phí tạo
ma trận khoảng cách là `O(n²d)`.

Bản cài đặt dense của nhóm dùng `cdist` để tạo ma trận khoảng cách, sau đó
quét lại các khối khoảng cách ở từng tầng. Vì vậy, với `h` tầng, nhóm ghi nhận
cận bảo thủ hơn:

$$
T_{\mathrm{dense}} = O(n^2d + hn^2)
$$

Hai cách phân tích khác nhau vì bài báo mô tả chi phí tìm láng giềng ở mức
thuật toán, còn implementation của nhóm thực hiện lại việc tìm kiếm trên ma
trận ở mỗi tầng.

## 3. Torque kNN + MST

`build_tree_large()` không lưu ma trận khoảng cách đầy đủ.

- Tìm láng giềng bằng KD-tree: thường gần `O(n log n)` ở số chiều thấp.
- Dựng MST bằng Borůvka: thường gần `O(n log n)` với `k` và `d` cố định.
- Xử lý một tầng gộp: `O(n log n)`.
- Xử lý toàn bộ `h` tầng: `O(hn log n)`.
- Bộ nhớ danh sách kNN và MST: `O(nk + nd)`.

Do đó, trong điều kiện số chiều thấp, số tầng vừa phải và ít truy vấn lại:

$$
T_{\mathrm{large}} = O(n\log n + hn\log n)
$$

$$
S_{\mathrm{large}} = O(nk + nd)
$$

Đây là ước lượng thực tế, không phải cận xấu nhất. Số tầng `h` phụ thuộc vào
dữ liệu. Khi danh sách kNN chưa đủ chứng cứ, chương trình tăng `k`, chia truy
vấn thành các block và có thể dựng KD-tree trên phần bù của cụm.

## 4. So sánh với phương pháp khác

| Phương pháp | Thời gian | Bộ nhớ | Điều kiện |
|---|---:|---:|---|
| HAC chuẩn | `O(n³)` | `O(n²)` | Cài đặt agglomerative trực tiếp |
| HAC single-link tối ưu | khoảng `O(n²)` | `O(n²)` | Dùng cấu trúc dữ liệu tối ưu |
| DPC dense | `O(n²d)` | `O(n²)` | Tính khoảng cách giữa mọi cặp điểm |
| FINCH brute-force | `O(n²d)` | `O(n²)` | Tìm láng giềng bằng khoảng cách đầy đủ |
| FINCH dùng nearest-neighbor | phụ thuộc bộ tìm kiếm | thường thấp hơn | Phụ thuộc implementation |
| Torque dense của nhóm | `O(n²d + hn²)` | `O(n²)` | Quét ma trận ở mỗi tầng |
| Torque kNN + MST | thường gần `O(hn log n)` | `O(nk + nd)` | Số chiều thấp, ít truy vấn lại |

Cận `O(n³)` của HAC chuẩn là cận được bài báo sử dụng để so sánh. Một số
implementation tối ưu, đặc biệt với single-link, có thể đạt khoảng `O(n²)`.
DPC dense cần tính hoặc lưu khoảng cách giữa nhiều cặp điểm nên có chi phí
bậc hai. FINCH phụ thuộc vào cách tìm nearest neighbor: brute-force có thể
có chi phí `O(n²d)`, còn cấu trúc tìm kiếm gần đúng có cận khác.

Các nguồn tham khảo gồm bài báo Torque Clustering, Johnson (1967) về HAC,
Rodriguez và Laio (2014) về DPC, và Sarfraz cùng cộng sự (2019) về FINCH.
Các cận phụ thuộc implementation nên chỉ dùng để so sánh định tính.

## 5. Yếu tố ảnh hưởng thực tế

Bản kNN + MST thường tiết kiệm bộ nhớ rõ rệt, nhưng thời gian chạy có thể
tăng khi:

- số chiều lớn;
- KD-tree phải truy vấn phần bù của cụm;
- các cụm lớn nằm cách xa nhau;
- số tầng gộp `h` tăng.

Chi phí thực tế khi số chiều tăng được ghi trong
`docs/C05_du_lieu_lon.md`, mục 5.

Benchmark này chỉ đo thời gian, không đo RAM. Nhận xét về bộ nhớ dựa trên
phân tích lý thuyết và số liệu độc lập trong `docs/C05_du_lieu_lon.md`.

Kết quả benchmark phụ thuộc vào máy chạy, phiên bản thư viện, giá trị `k`,
seed và cách sinh dữ liệu. Vì vậy, số đo thực tế chỉ dùng để minh họa và
không thay thế cho phân tích cận lý thuyết.

## 6. Nguồn

- [Yang và Lin, IEEE TPAMI 2025](../paper/paper.pdf)
- [C05 – Dữ liệu lớn](C05_du_lieu_lon.md)
- [Quy tắc gộp và ký hiệu](P03_quy_tac_gop.md)
- [Johnson, 1967](https://doi.org/10.1007/BF02289588)
- [Rodriguez và Laio, 2014](https://doi.org/10.1126/science.1242072)
- [Sarfraz và cộng sự, 2019](https://doi.org/10.1109/CVPR.2019.00914)

## 7. Benchmark thực tế

### Cấu hình

- Hệ điều hành: macOS
- Python: 3.12.6
- Dữ liệu: `make_blobs`, 5 cụm, 2 chiều, `cluster_std=1.0`
- Seed: 0
- Bản large: `k=10`
- Mỗi cấu hình chạy một lần
- Chỉ đo thời gian dựng cây
- Không đo RAM

### Kết quả

| n | Torque dense (giây) | Torque kNN + MST (giây) | Số tầng |
|---:|---:|---:|---:|
| 500 | 0,012511 | 0,005930 | 7 |
| 1.000 | 0,036191 | 0,012229 | 7 |
| 2.000 | 0,154959 | 0,024553 | 10 |
| 5.000 | 0,730664 | 0,085009 | 8 |
| 10.000 | Không chạy | 0,215918 | 10 |
| 20.000 | Không chạy | 0,428244 | 13 |

Cả hai bản đều tạo đúng `n - 1` cạnh. Trên dữ liệu hai chiều này, bản kNN +
MST nhanh hơn bản dense. Ở `n = 5.000`, thời gian đo được của bản large thấp
hơn bản dense khoảng chín lần.

Bản dense không được chạy ở `n = 10.000` và `n = 20.000` vì cần ma trận
khoảng cách đầy đủ và có thể sử dụng nhiều bộ nhớ. Bản dense cần nhiều bộ nhớ
hơn về mặt lý thuyết do phải lưu ma trận khoảng cách `n × n`; benchmark hiện
tại không trực tiếp đo RAM.

Các số đo trên là kết quả của một lần chạy trên một máy cụ thể. Chúng không
phải cận lý thuyết và có thể thay đổi theo phần cứng, phiên bản thư viện,
tải hệ thống và cách cài đặt.
