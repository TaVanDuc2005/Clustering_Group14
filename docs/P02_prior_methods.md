# P02 – Phân tích phương pháp trước và bảng so sánh

## 1. Density Peaks Clustering (DPC)
DPC của Rodriguez & Laio (Science, 2014) dựa trên hai đại lượng: mật độ cục bộ ρ_i và khoảng cách δ_i tới điểm có mật độ cao hơn gần nhất. Các điểm có cả ρ và δ lớn được xem là ứng viên tâm cụm; các điểm còn lại được gán theo quan hệ với điểm mật độ cao hơn.

**Điểm mạnh:** trực quan; có thể phát hiện cụm không cầu; ý tưởng dựa trên mật độ giúp phân biệt các vùng dữ liệu.

**Hạn chế liên quan:** cần lựa chọn ngưỡng/tham số mật độ hoặc quyết định tâm cụm từ decision graph; việc chọn tâm có yếu tố chủ quan. Khi dữ liệu có mật độ không đồng nhất, một cụm có thể chứa nhiều đỉnh cục bộ hoặc cụm thưa có thể không có đỉnh nổi bật. Việc gán điểm theo điểm mật độ cao hơn cũng có thể lan truyền lỗi từ tâm/đường gán ban đầu.

## 2. Hierarchical Agglomerative Clustering (HAC)
HAC bắt đầu từ mỗi mẫu là một cụm và lặp lại việc gộp hai cụm theo một linkage (single, complete, average, Ward...). Quá trình tạo dendrogram; người dùng cắt cây để lấy phân hoạch.

**Điểm mạnh:** khung phân cấp rõ ràng; không cần gán nhãn; dendrogram thể hiện quan hệ lồng nhau; nhiều lựa chọn linkage phù hợp các giả định khác nhau.

**Hạn chế liên quan:** cách đo khoảng cách giữa cụm phụ thuộc linkage; single-linkage dễ tạo chaining, complete/average có thiên hướng hình học khác nhau; việc chọn số cụm/mức cắt thường cần người dùng quyết định. Bản HAC phổ biến dựa trên ma trận khoảng cách hoặc cập nhật cấu trúc có thể tốn bộ nhớ/thời gian lớn khi n tăng.

## 3. FINCH
FINCH (First Integer Neighbor Clustering Hierarchy) xây dựng phân cấp dựa trên quan hệ láng giềng gần nhất đầu tiên, tạo các mức phân cụm mà không cần người dùng chỉ định số cụm trước. Bài báo TC dùng FINCH làm một trong các phương pháp đối chiếu.

**Điểm mạnh:** đơn giản, ít tham số; xây dựng phân cấp nhanh dựa trên nearest-neighbor relations; tự tạo các mức cụm.

**Hạn chế liên quan:** quyết định dựa nhiều vào quan hệ láng giềng gần nhất; nếu nearest-neighbor relation tạo kết nối không phù hợp thì có thể xuất hiện gộp sai. Chính bài báo Torque cũng thảo luận rằng kết quả FINCH có thể chứa các phép gộp sai trong một số tình huống, do sử dụng quan hệ láng giềng mà không có ràng buộc khối lượng tương tự TC.

## 4. Bảng so sánh

| Tiêu chí | DPC | HAC | FINCH | Torque Clustering |
|---|---|---|---|---|
| Cơ sở | Mật độ và khoảng cách tới điểm mật độ cao hơn | Linkage giữa các cụm | Quan hệ láng giềng gần nhất | Mass-constrained nearest-neighbor merging |
| Cấu trúc phân cấp | Không phải trọng tâm của DPC cơ bản | Có | Có | Có |
| Số cụm | Cần chọn tâm/ngưỡng | Cần chọn mức cắt | Tạo nhiều mức phân cấp | Có bước ước lượng tự động |
| Yếu tố quyết định | Mật độ, δ, chọn tâm | Metric và linkage | Nearest-neighbor relation | Mass, distance, torque |
| Rủi ro điển hình | Nhạy với lựa chọn tâm và mật độ không đồng nhất | Chaining/linkage bias, cắt cây | Gộp sai do quan hệ láng giềng | Nhạy với metric, tie-breaking và chính sách cắt |
| Mở rộng | Tùy biến thể | Thường khó ở quy mô lớn | Thiết kế nhanh hơn | Bài báo đề cập ANN cho dữ liệu lớn |

## 5. Nhận xét tổng hợp
TC có thể xem là nỗ lực kết hợp ưu điểm của phân cấp và thông tin mật độ/khối lượng. Khác biệt cốt lõi không phải chỉ là dùng nearest neighbor, mà là ràng buộc hướng gộp bằng mass và dùng torque để đánh giá cạnh. Tuy nhiên, việc tự động hóa không loại bỏ hoàn toàn ảnh hưởng của metric, quy tắc xử lý khoảng cách bằng nhau và chính sách cắt cây. Đây là các yếu tố nhóm cần kiểm tra trong thực nghiệm tái hiện.

## Tài liệu tham khảo nền
- A. Rodriguez and A. Laio, “Clustering by fast search and find of density peaks,” *Science*, vol. 344, no. 6191, pp. 1492–1496, 2014.
- S. C. Johnson, “Hierarchical clustering schemes,” *Psychometrika*, vol. 32, pp. 241–254, 1967.
- S. Sarfraz, V. Sharma, and R. Stiefelhagen, “Efficient parameter-free clustering using first neighbor relations,” *CVPR*, 2019.
