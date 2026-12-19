# P01 – Bối cảnh, động lực và đóng góp

## Bối cảnh
Phân cụm là bài toán học không giám sát nhằm chia dữ liệu thành các nhóm có cấu trúc tương đồng mà không cần nhãn trong quá trình học. Trong dữ liệu thực, cụm có thể khác nhau về hình dạng, kích thước và mật độ; đồng thời có thể tồn tại nhiễu và điểm ngoại lai. Vì vậy, một thuật toán phân cụm hữu ích cần xử lý được cấu trúc phi cầu, mật độ không đồng nhất và giảm phụ thuộc vào việc người dùng phải chỉ định trước số cụm.

## Động lực của bài báo
Các phương pháp phân cụm phân cấp truyền thống thường dựa vào khoảng cách giữa các cụm và tạo cây phân cấp, nhưng có thể tốn kém khi số mẫu lớn; việc chọn mức cắt cây để xác định số cụm cũng thường cần quyết định bổ sung. DPC tìm các tâm cụm dựa trên mật độ cục bộ và khoảng cách tới điểm có mật độ cao hơn, nhưng việc lựa chọn tâm và gán nhãn có thể nhạy với cấu trúc mật độ, đặc biệt khi cụm có mật độ không đồng đều hoặc không có một đỉnh mật độ đại diện rõ ràng.

## Ý tưởng chính của Torque Clustering
Torque Clustering (TC) xây dựng cấu trúc phân cấp bằng cách nối một cụm với láng giềng gần nhất thỏa điều kiện so sánh khối lượng (mass). Mỗi cạnh lưu thông tin về khối lượng kết hợp M và khoảng cách D; tích M·D được dùng như đại lượng torque để hỗ trợ phát hiện kết nối bất thường và cắt cây. Sau đó, phương pháp ước lượng số cụm tự động và có bước nhận diện điểm nhiễu/halo. Với dữ liệu lớn, bài báo thảo luận việc sử dụng tìm kiếm láng giềng gần đúng để giảm chi phí.

## Đóng góp của bài báo
1. **Đóng góp thuật toán:** đề xuất quy tắc gộp phân cấp dựa trên quan hệ khối lượng và láng giềng gần nhất, thay vì chỉ dùng linkage distance truyền thống.
2. **Đóng góp tiêu chí:** kết hợp khối lượng và khoảng cách qua torque để nhận diện các kết nối có khả năng nối qua ranh giới cụm.
3. **Tự động hóa:** thiết kế bước ước lượng số cụm và phát hiện halo/noise, giảm nhu cầu đặt số cụm trước.
4. **Khả năng mở rộng:** thảo luận cách sử dụng approximate nearest neighbors cho dữ liệu quy mô lớn.
5. **Đánh giá thực nghiệm:** so sánh với nhiều thuật toán trên nhiều bộ dữ liệu với các hình dạng, mật độ và quy mô khác nhau.

## Ví dụ trực quan
Hãy tưởng tượng hai vùng dữ liệu: vùng A dày đặc với nhiều điểm, vùng B thưa hơn. Nếu chỉ xét khoảng cách giữa hai cụm, một điểm ở rìa có thể tạo kết nối ngắn dù hai vùng thuộc hai cấu trúc khác nhau. TC đưa thêm mass vào quyết định gộp: một cụm chỉ nối theo hướng láng giềng gần nhất khi quan hệ khối lượng cho phép. Sau khi xây dựng cây, cạnh có torque bất thường có thể là dấu hiệu nối giữa các cấu trúc lớn khác nhau và được xem xét khi cắt cây.

## Phạm vi và lưu ý
Mô tả trên là diễn giải khái niệm, không thay thế phần định nghĩa toán học ở Method. Các lựa chọn triển khai cụ thể của nhóm (xử lý hòa khoảng cách, số tầng, metric và chính sách cắt) cần được nêu riêng, không gán thành quy định của bài báo nếu bài không chỉ rõ.
