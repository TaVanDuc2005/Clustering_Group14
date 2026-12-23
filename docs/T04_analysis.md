# T04 – Phân tích nguyên nhân sai lệch

## 1. Kết quả định lượng

Trong 8 bộ dữ liệu thực, notebook hiện tại ghi nhận **5/8 bộ khớp** đồng thời K, NMI và ACC khi làm tròn 4 chữ số. Ba trường hợp cần phân tích:

| Dataset | K bài | K nhóm | NMI bài | NMI nhóm | ACC bài | ACC nhóm | ARI nhóm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shuttle | 4 | 3 | 0.6389 | 0.5564 | 0.9063 | 0.9057 | 0.6138 |
| Haberman | 3 | 95 | 0.0847 | 0.1464 | 0.7549 | 0.0359 | 0.0013 |
| Zoo | 6 | 6 | 0.8988 | 0.8913 | 0.9208 | 0.9109 | 0.9398 |

## 2. Haberman – sai lệch nghiêm trọng về số cụm

Nhóm thu được 95 cụm trong khi bảng bài báo ghi 3 cụm. ACC giảm còn 0.0359, ARI chỉ 0.0013. Đây là dấu hiệu phân mảnh quá mức: thuật toán giữ lại quá nhiều nhánh/cụm nhỏ sau bước cắt cây.

NMI nhóm (0.1464) cao hơn số bài báo (0.0847) nhưng không thể xem là cải thiện. NMI có thể tăng trong một số phép chia nhỏ/phân mảnh; cần đọc đồng thời K, ACC và ARI. ARI gần 0 cho thấy mức đồng thuận điều chỉnh theo ngẫu nhiên rất thấp.

**Giả thuyết cần kiểm chứng:** lựa chọn metric cosine trên bộ chỉ có 3 thuộc tính, cách xử lý dữ liệu/chuẩn hóa, và quy tắc cắt TGap có thể làm thay đổi cấu trúc khoảng cách. Không đủ bằng chứng trong CSV để khẳng định riêng yếu tố nào là nguyên nhân.

## 3. Shuttle – khác biệt khi có khoảng cách bằng nhau

Bài báo ghi K=4, nhóm thu được K=3. ACC gần như tương đương (0.9057 so với 0.9063), nhưng NMI thấp hơn (0.5564 so với 0.6389).

Notebook nhóm có phân tích hoán vị thứ tự dòng (`results/02_shuttle_permutations.csv`). Kết quả phụ thuộc thứ tự khi có nhiều khoảng cách bằng nhau, vì tie-breaking có thể ảnh hưởng cạnh được chọn trong quá trình gộp. Do đó đây là một nguồn bất định tái lập cần công khai, không nên mô tả kết quả như hoàn toàn bất biến.

## 4. Zoo – đúng K nhưng khác nhãn

Cả bài và nhóm đều tìm được 6 cụm, nhưng ACC nhóm (0.9109) thấp hơn bài (0.9208). Điều này cho thấy đúng số cụm không đảm bảo phân hoạch trùng khớp. Chênh lệch nhỏ có thể đến từ tie-breaking, metric/khoảng cách hoặc chi tiết tiền xử lý.

## 5. Giới hạn của kết luận

- Bản thảo bài báo không mô tả đầy đủ mọi chi tiết tiền xử lý và lựa chọn metric cho các bộ dữ liệu thực; nhóm đã tự lựa chọn metric theo tài liệu nội bộ.
- Nhóm chưa đối chiếu trực tiếp được với mã MATLAB gốc do mã được cung cấp ở dạng P-code không chạy được trong Octave theo ghi chú C06.
- Nhóm chọn cấu hình `candidate="layer>=1"` và `cut_policy="paper"` sau khi đã xem kết quả bài báo; vì vậy cần công khai đây không phải phép tái hiện mù hoàn toàn.
- CSV hiện tại không đủ để kết luận nhân quả. Cần chạy kiểm soát từng yếu tố: metric, chuẩn hóa, tie-breaking, candidate edges và tham số cắt.

## 6. Thí nghiệm bổ sung đề xuất

1. Với Haberman: chạy Euclidean và cosine; có/không chuẩn hóa từng thuộc tính; báo cáo K, NMI, ACC, ARI.
2. Với Shuttle: cố định seed và thử nhiều hoán vị dòng; ghi phân phối K/NMI/ACC/ARI.
3. Với Zoo: kiểm tra các trường hợp khoảng cách bằng nhau và thứ tự dữ liệu.
4. Lưu toàn bộ cấu hình vào W&B và thêm phiên bản thư viện/commit hash vào config.

**Kết luận:** sai lệch tập trung ở việc xác định số cụm (Haberman, Shuttle) và gán nhãn (Zoo). Đây là bằng chứng cần được trình bày như giới hạn tái lập/cấu hình, không nên gán nguyên nhân chắc chắn khi chưa có thí nghiệm kiểm soát.
