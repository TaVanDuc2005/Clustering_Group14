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

# Bản thảo các phần báo cáo – Chí Thành

> Bản thảo các phần được giao cho Chí Thành. Cần ghép với Method, Ablation, Dataset mới và phần tổng thể của nhóm trước khi xuất báo cáo cuối 10–15 trang.

## 2. Giới thiệu (Introduction)

Phân cụm (clustering) là một bài toán học không giám sát nền tảng nhằm tổ chức dữ liệu thành các nhóm mà không dựa vào nhãn lớp trong quá trình khớp mô hình. Các tập dữ liệu thực tế thường chứa các cụm có hình dạng, kích thước và mật độ khác nhau, đi kèm với nhiễu và các điểm ngoại lai. Những đặc điểm này khiến một giả định hình học đơn lẻ hoặc số lượng cụm được chọn thủ công khó hoạt động ổn định.

Phân cụm phân cấp (hierarchical clustering) cung cấp một biểu diễn hữu ích cho cấu trúc nhóm lồng nhau, nhưng các phương pháp kết tụ truyền thống phụ thuộc mạnh vào tiêu chí liên kết (linkage criterion) được chọn và thường yêu cầu một ngưỡng cắt do người dùng định nghĩa để thu được phân hoạch cuối cùng. Phân cụm đỉnh mật độ (Density Peak Clustering – DPC) mang lại một hướng tiếp cận dựa trên mật độ, nhưng việc xác định tâm cụm từ đồ thị quyết định có thể đòi hỏi nhận định thủ công không tầm thường và gặp khó khăn khi mật độ cục bộ không đồng nhất. FINCH giảm sự phụ thuộc tham số bằng cách sử dụng quan hệ láng giềng gần nhất đầu tiên, nhưng chỉ riêng quan hệ láng giềng gần nhất có thể tạo ra các phép hợp nhất không mong muốn.

Yang và Lin đề xuất Torque Clustering (TC), phương pháp xây dựng cấu trúc phân cấp bằng cách hợp nhất một cụm với cụm láng giềng gần nhất dưới ràng buộc về khối lượng (mass). Mỗi liên kết được tạo ra được đặc trưng bởi một thành phần khối lượng và một khoảng cách liên cụm; tích của chúng, gọi là mô-men xoắn (torque), được dùng để nhận diện các liên kết bất thường phục vụ việc cắt cây. Phương pháp này còn bao gồm bước ước lượng tự động số lượng cụm và nhận diện vùng hào quang/nhiễu (halo/noise). Bài báo đánh giá TC trên các tập dữ liệu tổng hợp và thực tế, đồng thời so sánh với một tập hợp rộng các phương pháp phân cụm.

Dự án này tái lập các kết quả thực nghiệm chính bằng một cài đặt độc lập, nghiên cứu các sai lệch giữa giá trị tái lập và giá trị công bố, đồng thời mở rộng đánh giá thông qua các đường cơ sở có kiểm soát (controlled baselines), thực nghiệm cắt bỏ (ablation experiments) và một tập dữ liệu bổ sung. Cài đặt của chúng tôi cũng khảo sát hướng tiếp cận đồ thị $k$-láng giềng gần nhất và cây khung nhỏ nhất ($k$NN+MST) cho các tập dữ liệu lớn hơn. Báo cáo phân biệt rõ các kết quả tái lập trực tiếp từ bài báo với các lựa chọn cài đặt do nhóm đưa ra.

## 4.1 Điểm mạnh và 4.2 Giả định

### Điểm mạnh được hỗ trợ bởi bằng chứng hiện tại
1. **Tái lập mạnh mẽ trên bộ chuẩn tổng hợp.** Tệp kết quả hiện tại ghi nhận số lượng cụm dự đoán khớp trên cả chín tập dữ liệu tổng hợp; các tập dữ liệu có nhãn cũng cho thấy giá trị NMI/ACC khớp với bài báo ở độ chính xác hiển thị trong hầu hết các trường hợp.
2. **Độ phủ bộ chuẩn rộng.** Cài đặt đánh giá chín tập dữ liệu tổng hợp và tám tập dữ liệu thực tế từ bộ dữ liệu được bài báo công bố, đồng thời báo cáo NMI, ACC, ARI, Silhouette, DBI, CH, tỷ lệ nhiễu và thời gian chạy khi áp dụng được.
3. **Lộ trình khả năng mở rộng rõ ràng.** Kho mã chứa một cài đặt kNN+MST riêng biệt giúp tránh việc xây dựng ma trận khoảng cách dày $n \times n$, cùng với các kiểm thử và benchmark độ phức tạp.
4. **Kỹ thuật đảm bảo khả năng tái lập.** Siêu dữ liệu tập dữ liệu bao gồm số chiều, lựa chọn độ đo, mã băm SHA-256 và giao diện theo dõi chung; bộ kiểm thử cung cấp các kiểm tra hồi quy và tính đúng đắn.

### Các giả định và điều kiện ảnh hưởng đến kết quả
- Độ đo khoảng cách được chọn phản ánh có ý nghĩa mức độ tương đồng của tập dữ liệu. Bài báo không đặc tả đầy đủ mọi chi tiết về độ đo/chuẩn hóa cho dữ liệu thực, nên một số lựa chọn là quyết định cài đặt.
- Việc xử lý hòa (tie-breaking) giữa các khoảng cách bằng nhau là ổn định hoặc có tác động hạn chế. Kết quả hoán vị trên Shuttle cho thấy thứ tự/các trường hợp hòa có thể ảnh hưởng đến cấu trúc phân cấp thu được.
- Chính sách cạnh ứng viên (candidate-edge policy) và chính sách cắt (cut policy) được chọn là phù hợp. Nhóm sử dụng `candidate="layer>=1"` và `cut_policy="paper"`; lựa chọn này cần được công bố minh bạch vì nó được chọn sau khi kiểm tra các kết quả đã công bố.
- Quan hệ khối lượng là đại diện hữu ích để phân biệt các phép hợp nhất nội cụm và liên cụm trên các mật độ khác nhau.
- Định nghĩa halo (thành phần liên thông lớn nhất trong một cụm cuối cùng) là phù hợp để nhận diện nhiễu trên các tập dữ liệu được đánh giá.

## 5.1 Thực nghiệm tái lập và 5.2 Phân tích sai lệch

Kho mã hiện tại chứa hai notebook thực nghiệm chính. Trên chín tập dữ liệu tổng hợp, số lượng cụm tái lập khớp với số lượng được bài báo công bố trên cả chín tập. Trên tám tập dữ liệu thực tế, năm tập tái lập được K, NMI và ACC khớp đến bốn chữ số thập phân. Ba trường hợp sai lệch là Shuttle, Haberman và Zoo.

Haberman là sự không khớp lớn nhất: bài báo công bố ba cụm, trong khi cài đặt hiện tại trả về 95. Chỉ số ACC của nó là 0.0359 và ARI là 0.0013, cho thấy một phân hoạch bị phân mảnh nghiêm trọng. Mặc dù NMI của nó cao hơn giá trị của bài báo, điều này không nên được diễn giải là phân cụm tốt hơn vì tự thân NMI không phạt mọi dạng phân mảnh quá mức giống như ARI và ACC.

Với Shuttle, cài đặt trả về ba cụm thay vì bốn. ACC gần với giá trị được công bố, trong khi NMI thấp hơn. Kho mã bao gồm một thực nghiệm hoán vị hàng, cho thấy độ nhạy với cách xử lý hòa khi xuất hiện các khoảng cách bằng nhau. Với Zoo, số lượng cụm dự đoán khớp nhau, nhưng ACC thấp hơn, cho thấy sự trùng khớp về $K$ không đảm bảo phép gán nhãn giống hệt nhau.

Các sai lệch này cần được diễn giải một cách thận trọng. Các chi tiết thực nghiệm được bài báo công bố không xác định hoàn toàn mọi lựa chọn tiền xử lý và khoảng cách, và nhóm chưa chạy trực tiếp cài đặt MATLAB P-code gốc. Do đó, bằng chứng hiện tại chỉ ra các yếu tố hợp lý—độ đo khoảng cách, chuẩn hóa, xử lý hòa và cấu hình cắt cây—nhưng chưa cô lập được một lời giải thích nhân quả duy nhất. Cần có thêm các lượt chạy có kiểm soát trước khi đưa ra kết luận quy gán dứt khoát.

## 1. Tóm tắt (Summary)

Dự án này nghiên cứu và cài đặt độc lập Torque Clustering, một phương pháp phân cụm phân cấp kết hợp quan hệ láng giềng gần nhất với khối lượng cụm và tiêu chí dựa trên mô-men xoắn. Quá trình tái lập hiện tại khớp với số lượng cụm được công bố trên cả chín tập dữ liệu tổng hợp và khớp cả ba đại lượng chính được công bố trên năm trong tám tập dữ liệu thực tế. Sai lệch lớn nhất xảy ra trên Haberman, nơi cài đặt tạo ra sự phân mảnh quá mức đáng kể. Kho mã cũng bao gồm một cài đặt kNN+MST cho các tập dữ liệu lớn hơn và bộ kiểm thử cho các thành phần cốt lõi.

## 6. Kết luận (Conclusion)

Các kết quả tái lập ủng hộ tính hiệu quả của cài đặt trên các tập dữ liệu tổng hợp đã kiểm thử, trong khi các thực nghiệm trên dữ liệu thực cho thấy phân hoạch cuối cùng vẫn có thể nhạy cảm với lựa chọn độ đo, các trường hợp hòa và quyết định cắt. Đặc biệt, kết quả trên Haberman và Shuttle cho thấy việc chọn tự động số lượng cụm không đồng nhất về độ tin cậy trong mọi điều kiện dữ liệu. Hướng tiếp cận kNN+MST mang lại một định hướng khả năng mở rộng thực tiễn, nhưng hành vi xấp xỉ và xử lý hòa của nó cần được đánh giá tách biệt khỏi cài đặt khoảng cách dày chính xác.

Các bước tiếp theo là hoàn thiện các thực nghiệm đường cơ sở có kiểm soát và thực nghiệm cắt bỏ, kiểm thử trên một tập dữ liệu bên ngoài, và chạy các phân tích độ nhạy cho các trường hợp dữ liệu thực có sai lệch. Mọi khẳng định trong báo cáo cuối cùng nên được gắn với các lượt chạy CSV/W&B cuối cùng và tách biệt rõ ràng giữa quy trình do bài báo quy định với các lựa chọn cài đặt của nhóm.

## 7. Tài liệu tham khảo (References)

[1] J. Yang và C.-T. Lin, “Autonomous Clustering by Fast Find of Mass and Distance Peaks,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, tập 47, số 7, trang 5336–5349, tháng 7 2025, doi: 10.1109/TPAMI.2025.3535743.

[2] A. Rodriguez và A. Laio, “Clustering by fast search and find of density peaks,” *Science*, tập 344, số 6191, trang 1492–1496, 2014.

[3] S. C. Johnson, “Hierarchical clustering schemes,” *Psychometrika*, tập 32, trang 241–254, 1967.

[4] S. Sarfraz, V. Sharma và R. Stiefelhagen, “Efficient parameter-free clustering using first neighbor relations,” trong *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.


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
