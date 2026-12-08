# P05 – Phần "tự động": mass/distance peaks, tự chọn số cụm, phát hiện nhiễu

Nguồn duy nhất: bài TPAMI 2025 của Yang & Lin (bản PDF trong `paper/paper.pdf`), §2.2–2.5, Eq. (3)–(10), Algorithm 1 dòng 12–18.
Không dùng bản arXiv 2020. Ghi chú viết bằng lời của nhóm; chỗ bài báo không nói rõ được đánh dấu **[mở]**.

## 1. Ý tưởng trực quan

Sau khi gộp xong, ta có một "cây" gồm các kết nối giữa cụm với cụm. Phần lớn kết nối là *bình thường*: nối hai mảnh nhỏ nằm sát nhau
bên trong cùng một cụm thật. Chỉ vài kết nối là *bất thường*: nối hai khối đã lớn mà vẫn cách nhau xa, tức là hai cụm thật bị gộp nhầm.
Mỗi kết nối được mô tả bằng hai con số (bài báo mượn từ công thức hấp dẫn m₁m₂/r²):

- **M = θᵢ·θᵢᴺ**: tích số mẫu của hai cụm hai đầu (khối lượng "đòn bẩy").
- **D = d²**: bình phương khoảng cách ngắn nhất giữa hai cụm (chiều dài "đòn bẩy").

Vẽ mọi kết nối lên mặt phẳng (M, D) (decision graph) thì kết nối bất thường nằm tách hẳn ở góc lớn–lớn. Để khỏi nhìn bằng mắt, bài báo gộp hai số thành
**torque τ = M·D**, sắp giảm dần, rồi tìm chỗ "đứt gãy" lớn nhất trong dãy.

## 2. Tự chọn số cụm bằng TGap

1. Sắp các kết nối theo τ giảm dần → danh sách TSCL: τ̇₁ ≥ τ̇₂ ≥ …
2. Với mỗi vị trí i, TGapᵢ = ωᵢ · τ̇ᵢ / τ̇ᵢ₊₁ (Eq. 6), chỉ xác định khi τ̇ᵢ₊₁ ≠ 0.
   - τ̇ᵢ/τ̇ᵢ₊₁ là mức nhảy giữa hai torque liền kề: nhảy càng lớn thì cắt ở đó càng hợp lý.
   - ωᵢ ∈ [0, 1] là tỉ lệ các kết nối "đều lớn" (Large_C: τ, M, D cùng ≥ trung bình, Eq. 7) đã nằm trong i kết nối đầu (Eq. 8–9).
3. Chọn i có TGap lớn nhất; đặt L = i. Cắt L kết nối đầu danh sách khỏi G, các thành phần liên thông còn lại là **L + 1 cụm** (dòng 15–16).

**Vì sao cần ωᵢ** (bài báo, §2.4, diễn đạt lại): giả sử có ba cụm cân bằng A, B, C, khoảng cách A–B rất lớn, B–C cũng lớn nhưng nhỏ hơn A–B, và cả hai đều lớn hơn nhiều so với khoảng cách
trong từng cụm. Nếu chỉ nhìn tỉ số τ̇ᵢ/τ̇ᵢ₊₁, bước nhảy lớn nhất có thể nằm ngay sau kết nối A–B và ta chỉ cắt một cạnh (được {A}, {B, C}). Nhưng kết nối B–C cũng thuộc Large_C,
nên ω₁ = 1/2 làm giảm TGap₁, còn ω₂ = 1 giữ nguyên TGap₂, nhờ đó cắt cả hai.

Nếu đã biết trước số cụm K, bài báo (§3.3.2) cho phép bỏ TGap và coi K−1 kết nối có τ lớn nhất là bất thường (COIL-100: ACC 89,51% so với 86,33% của TC tự chọn).

## 3. Phát hiện nhiễu bằng kết nối halo

Sau khi cắt L cạnh, xét thêm tập Halo_C (Eq. 10): kết nối có M **nhỏ** (≤ trung bình), D **lớn** (≥ trung bình) và D/M lớn (≥ trung bình của D/M).
Đó là các "cầu" dài mà một đầu chỉ là mảnh rất nhỏ, tức điểm lẻ hoặc cụm nhỏ nằm lơ lửng. Cắt thêm các kết nối này và lấy thành phần liên thông
sẽ tách ra các tiểu cụm nhỏ, được coi là **cluster halo** (nhiễu) nằm trong L + 1 cụm (dòng 17–18). Bài báo nêu hạn chế: các trung bình là *toàn cục* nên khó bắt nhiễu không đều (§4.3).

## 4. Ví dụ tính tay (số liệu Bảng 1A/1B và Hình 2 của bài báo; giá trị trong bài đã làm tròn)

| Kết nối | M | D | τ = M·D |
|---|---:|---:|---:|
| C1 | 30 | 0,64 | 19,2 |
| C2 | 30 | 1,00 | 30 |
| C3 | 20 | 0,64 | 12,8 |
| C4 | 20 | 1,44 | 28,8 |
| C5 | 289 | 15,83 | 4 574,87 |
| C6 | 272 | 14,50 | 3 944 |

Trung bình: mean_τ ≈ 1 434,9; mean_M ≈ 110,17; mean_D = 5,675. Chỉ C5 và C6 thỏa cả ba điều kiện nên **Large_C = {C5, C6}**.

TSCL = C5, C6, C2, C4, C1, C3 (khớp Hình 2I).

| i | τ̇ᵢ / τ̇ᵢ₊₁ | ωᵢ | TGapᵢ |
|---:|---:|---:|---:|
| 1 | 4574,87 / 3944 ≈ 1,16 | 1/2 | 0,58 |
| 2 | 3944 / 30 ≈ 131,47 | 2/2 | **131,47** |
| 3 | 30 / 28,8 ≈ 1,04 | 1 | 1,04 |
| 4 | 28,8 / 19,2 = 1,5 | 1 | 1,5 |
| 5 | 19,2 / 12,8 = 1,5 | 1 | 1,5 |

TGap lớn nhất ở i = 2 nên L = 2: cắt C5, C6, còn 3 cụm (kích thước 17, 17, 16), đúng như Hình 2H. Halo_C: các kết nối C1–C4 có M nhỏ nhưng D (≤ 1,44) đều dưới mean_D = 5,675,
còn C5, C6 có M lớn, nên **Halo_C rỗng**. Bộ số này được dùng làm test đơn vị trong `tests/test_torque_cut.py`.

Ví dụ halo tự dựng (không phải của bài báo): M = [100, 100, 100, 100, 2, 2, 2], D = [1, 1, 1, 1, 9, 1, 1]. Khi đó mean_M = 58, mean_D ≈ 2,14, mean(D/M) ≈ 0,79;
chỉ kết nối thứ 5 (M = 2, D = 9, D/M = 4,5) thỏa cả ba điều kiện, các kết nối còn lại có D = 1 < mean_D.

## 5. Chỗ bài báo chưa xác định (nhóm phải chốt và ghi vào báo cáo)

- **[mở 1]** Kết nối của lớp mẫu đơn (mỗi cụm chỉ 1 mẫu) có được lưu vào M_all/D_all không? Algorithm 1 dòng 9 và phần độ phức tạp ("n−1 kết nối") nói có;
  Hình 1–2, Bảng 1 chỉ dùng kết nối từ lớp thứ hai (6 kết nối trên 50 mẫu). Hai cách cho mean_M, mean_D rất khác nhau. Code có cờ `candidate`.
- **[mở 2]** Điều kiện dừng: dòng 5 dừng khi còn ≤ 2 cụm, §2.1 và Hình 2E gộp đến còn một cụm. Dừng ở 2 cụm thì G còn 2 thành phần và "L + 1 cụm" không còn đúng với dữ liệu có đúng 2 cụm.
- **[mở 3]** Hòa, τ̇ᵢ₊₁ = 0, Large_C rỗng, hai cụm cùng khối lượng là láng giềng gần nhất của nhau (do dấu ≤ trong Eq. 1): xem các chính sách P1–P6 trong `src/torque_cut.py`.
- **[mở 4]** "Tiểu cụm nhỏ" của halo nhỏ đến mức nào, nhãn cuối của điểm nhiễu là gì, và ACC/NMI tính trên φ hay có xử lý riêng điểm halo.
