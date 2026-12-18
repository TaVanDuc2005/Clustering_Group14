# C06 – Kiểm thử đúng đắn và đối chiếu kết quả
## 1. Ví dụ tay 8 điểm
Nhóm sử dụng dữ liệu một chiều:
~~~text
X = {0, 1, 3, 4, 8, 9, 10, 20}
~~~
Các cụm ở tầng đầu gồm:
- `A = {0, 1}`, khối lượng 2.
- `B = {3, 4}`, khối lượng 2.
- `C = {8, 9, 10, 20}`, khối lượng 4.
### Tầng 0
Các kết nối được tạo:
| Kết nối | M | D | τ |
|---|---:|---:|---:|
| `0–1` | 1 | 1 | 1 |
| `3–4` | 1 | 1 | 1 |
| `8–9` | 1 | 1 | 1 |
| `10–9` | 1 | 1 | 1 |
| `20–10` | 1 | 100 | 100 |
Sau khi lấy thành phần liên thông, còn ba cụm `A`, `B`, `C`.
### Tầng 1
Cụm `A` nối với `B`, vì hai cụm có cùng khối lượng và khoảng cách giữa
chúng là 2:
| Kết nối | M | D | τ |
|---|---:|---:|---:|
| `A–B` | 4 | 4 | 16 |
Cụm `C` không nối với `B` ở tầng này vì khối lượng của `C` là 4, còn khối
lượng của `B` là 2.
Sau tầng này còn hai cụm:
~~~text
AB = {0, 1, 3, 4}
C  = {8, 9, 10, 20}
~~~
### Tầng 2
Cụm `AB` nối với `C`:
| Kết nối | M | D | τ |
|---|---:|---:|---:|
| `AB–C` | 16 | 16 | 256 |
Tổng cộng có `7 = n - 1` kết nối. Các giá trị torque theo thứ tự tạo ra:
~~~text
1, 1, 1, 1, 100, 16, 256
~~~
## 2. Kết quả kiểm thử
Các test trong `tests/test_c06_correctness.py` xác nhận:
- `M`, `D` và `τ` khớp phép tính độc lập.
- Cây có đúng `n - 1` cạnh.
- Đồ thị cuối liên thông.
- Số cụm theo từng tầng là `[8, 3, 2]`.
- Số tầng gộp là 3.
- Khi biết trước `K = 3`, hai kết nối có torque lớn nhất là `256` và `100`.
  Sau khi cắt, kết quả gồm ba cụm:
  `{0,1,3,4}`, `{8,9,10}` và `{20}`.
- Với cơ chế tự chọn số cụm:
  - `candidate="layer>=1"` cho 2 cụm:
    `{0,1,3,4}` và `{8,9,10,20}`.
  - `candidate="all"` cho 4 cụm.

## 3. Đối chiếu với code MATLAB/Octave
Mã nguồn tác giả cung cấp bao gồm tệp `TorqueClustering.p`, là mã P-code
của MATLAB. Tệp này không thể được thực thi bằng GNU Octave và cần môi
trường MATLAB tương thích. Vì nhóm chưa có môi trường đó, C06 chưa bao gồm
đối chiếu trực tiếp với kết quả chạy từ mã gốc.
Thay vào đó, nhóm kiểm tra tính đúng đắn của cài đặt bằng phép tính độc lập
dựa trên các quy tắc gộp và công thức Eq. (1)–(5) trong bài báo. Phép kiểm tra
xác nhận các giá trị `M`, `D`, `τ`, số tầng gộp, số cạnh của cây và phân hoạch
thu được trên ví dụ 8 điểm.
Việc đối chiếu trực tiếp với mã MATLAB gốc được xem là hướng bổ sung khi có
môi trường MATLAB phù hợp. Kết quả kiểm thử hiện tại không sử dụng hoặc sao
chép mã nguồn của tác giả.