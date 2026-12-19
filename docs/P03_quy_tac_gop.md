# P03 – Quy tắc gộp theo khối lượng và các đại lượng M, D, τ

Nguồn: Yang & Lin, IEEE TPAMI 2025 (`paper/paper.pdf`), §1 (đoạn ý tưởng), §2.1–2.3, Eq. (1)–(5), Algorithm 1 dòng 3–12.
Ký hiệu theo `docs/notation.md`. Công thức đánh số (P3.k) là số của ghi chú này; số trong ngoặc vuông là số trong bài báo.
Các mục 5–6 là nhận xét và chứng minh của nhóm, bài báo không nêu.

## 1. Ý tưởng trực quan

Bài báo lấy cảm hứng từ cách các thiên hà sáp nhập. Thiên văn học quan sát thấy *sáp nhập nhỏ* (một thiên hà nhỏ bị một thiên hà lớn hơn ở gần
hút vào) phổ biến hơn nhiều so với *sáp nhập lớn* (hai thiên hà lớn va nhau). TC bắt chước điều đó: **một cụm chỉ được nhập vào láng giềng gần nhất
nếu láng giềng đó không nhẹ hơn nó**. Cụm lớn cứ thế "hút" dần các cụm nhỏ xung quanh.

Định luật hấp dẫn F = G·m₁m₂/r² gợi ý hai con số mô tả mỗi lần sáp nhập: tích khối lượng m₁m₂ và bình phương khoảng cách r².
Một lần gộp bình thường thì ít nhất một trong hai số nhỏ. Lần gộp mà **cả hai số đều lớn** (hai khối nặng nằm xa nhau) là dấu hiệu
đang gộp nhầm hai cụm thật, cần cắt đi.

## 2. Định nghĩa

Cho tập dữ liệu X = {x₁, …, xₙ}, xⱼ ∈ ℝᵈ, và một khoảng cách d(·,·) giữa hai mẫu.
Bài báo không nêu dùng khoảng cách nào. Nhóm dùng Euclid cho 9 bộ tổng hợp, Atom và Cell-track; dùng cosine, d(x, y) = 1 − cos(x, y), cho 6 bộ thực còn lại (`docs/targets.md` mục 2 và 4).
Các định nghĩa dưới đây giống nhau với cả hai; với cosine thì D = (1 − cos)².

**Cụm và khối lượng.** Ở mỗi tầng ℓ, dữ liệu được chia thành tập cụm Γ = {Γ₁, …, Γₘ} rời nhau, phủ hết X. Khối lượng của cụm là số mẫu:

  θᵢ = |Γᵢ|.                                                                                   (P3.1)

Ở tầng 0 mỗi mẫu là một cụm: Γᵢ = {xᵢ}, θᵢ = 1, m = n.

**Khoảng cách giữa hai cụm** là khoảng cách ngắn nhất giữa hai thành viên (kiểu single-link):

  d(Γᵢ, Γⱼ) = min { d(x, y) : x ∈ Γᵢ, y ∈ Γⱼ }.                                               (P3.2)

**Láng giềng gần nhất** của Γᵢ là cụm Γᵢᴺ = argmin_{j ≠ i} d(Γᵢ, Γⱼ), khối lượng θᵢᴺ.
Nếu nhiều cụm cách đều, nhóm chọn cụm có chỉ số nhỏ nhất (`docs/notation.md`, [mở 3b]).

## 3. Quy tắc gộp

**Quy tắc nối [Eq. 1].** Cụm Γᵢ được nối tới láng giềng gần nhất của nó khi và chỉ khi láng giềng đó không nhẹ hơn:

  Γᵢ → Γᵢᴺ  ⟺  θᵢ ≤ θᵢᴺ.                                                                       (P3.3)

Mỗi kết nối là một cạnh trong đồ thị G có đỉnh là các mẫu. Nhóm lưu cạnh dưới dạng cặp mẫu (x, y) đạt cực tiểu trong (P3.2).

**Tạo tầng mới [Eq. 2].** Cụm của tầng tiếp theo là các thành phần liên thông của G:

  Γ ← CC(G).                                                                                   (P3.4)

**Vòng lặp.** Lặp (P3.3) → (P3.4) cho đến khi chỉ còn một cụm (Algorithm 1 dòng 5–11; về điều kiện dừng xem [mở 2] trong `docs/notation.md`).
G không bao giờ bị xóa cạnh trong lúc gộp, nên các tầng lồng nhau và tạo thành một cây phân cấp (dendrogram).

## 4. Hai đại lượng của mỗi kết nối và torque

Khi kết nối Cᵢ: Γᵢ → Γᵢᴺ được tạo ở tầng ℓ, ta ghi lại ngay hai số, dùng khối lượng **của tầng ℓ** (trước khi gộp):

  Mᵢ = θᵢ · θᵢᴺ                    (khối lượng của kết nối) [Eq. 3]                             (P3.5)
  Dᵢ = d(Γᵢ, Γᵢᴺ)²                 (độ dài của kết nối)   [Eq. 4]                             (P3.6)
  τᵢ = Mᵢ · Dᵢ                     (torque)               [Eq. 5]                             (P3.7)

- Vẽ mọi kết nối lên mặt phẳng (M, D) ta được **decision graph**: kết nối bình thường dồn về góc gần gốc, kết nối bất thường tách ra ở góc lớn–lớn.
- τ gộp hai trục thành một số để máy tự chọn mà không cần nhìn hình. Tên "torque" (mô-men xoắn = lực × cánh tay đòn) chỉ là so sánh hình thức.
- Bước dùng τ để chọn cạnh cắt (TSCL, TGap, Large_C, Halo_C) thuộc P05, xem `docs/P05_tu_dong_chon_cum.md`.

## 5. Ví dụ tính tay (nhóm tự dựng, dữ liệu 1 chiều)

X = {0, 1, 3, 4, 8, 9, 10, 20, 21}, n = 9. Kết quả dưới đây đã được kiểm tra lại bằng một script mô phỏng riêng.

**Tầng 0** (9 cụm, mọi θ = 1, nên mọi cụm đều nối được tới láng giềng gần nhất):

| Kết nối | Lý do | M | D | τ |
|---|---|---:|---:|---:|
| 0 – 1 | láng giềng gần nhất của nhau, chỉ lưu một lần | 1 | 1 | 1 |
| 3 – 4 | như trên | 1 | 1 | 1 |
| 8 – 9 | như trên | 1 | 1 | 1 |
| 10 → 9 | 9 là láng giềng gần nhất của 10 | 1 | 1 | 1 |
| 20 – 21 | như trên | 1 | 1 | 1 |

Thành phần liên thông → A = {0, 1} (θ = 2), B = {3, 4} (θ = 2), C = {8, 9, 10} (θ = 3), E = {20, 21} (θ = 2).

**Tầng 1:**

| Cụm | Láng giềng gần nhất | So khối lượng | Kết quả |
|---|---|---|---|
| A (2) | B, d = 2 | 2 ≤ 2 | nối A – B: M = 4, D = 4, τ = 16 |
| B (2) | A, d = 2 | 2 ≤ 2 | trùng cặp A – B, bỏ |
| C (3) | B, d = 4 | 3 > 2 | **không nối** (láng giềng nhẹ hơn) |
| E (2) | C, d = 10 | 2 ≤ 3 | nối E → C: M = 6, D = 100, τ = 600 |

→ AB = {0, 1, 3, 4} (θ = 4), CE = {8, 9, 10, 20, 21} (θ = 5).

**Tầng 2:** AB có láng giềng CE (d = 4, 4 ≤ 5) nên nối AB → CE: M = 20, D = 16, τ = 320. CE có láng giềng AB nhẹ hơn nên không nối. Còn một cụm, dừng.

Tổng cộng 8 = n − 1 kết nối. Hai kết nối có τ lớn hẳn là E → C (600) và AB → CE (320): đúng là hai "cầu" giữa ba nhóm điểm nhìn thấy bằng mắt.
Dù C cách B chỉ 4 đơn vị, ở tầng 1 C vẫn không nhập vào B vì B nhẹ hơn; việc nối hai khối này bị hoãn tới tầng 2, khi cả hai đã lớn, nên kết nối đó mang M lớn và dễ bị phát hiện.

## 6. Các tính chất rút ra (nhận xét của nhóm)

**(a) Mỗi tầng luôn có ít nhất một kết nối.** Cụm có θ nhỏ nhất luôn thỏa (P3.3) vì không cụm nào nhẹ hơn nó. Do đó số cụm giảm ít nhất 1 sau mỗi tầng, vòng lặp chắc chắn dừng.

**(b) G luôn là một rừng; khi gộp xong G là cây n − 1 cạnh.** Trong một tầng, mỗi cụm có tối đa một cạnh đi ra (tới láng giềng gần nhất).
Đi theo các cạnh này thì khoảng cách không tăng, nên chu trình chỉ có thể dài 2: hai cụm là láng giềng gần nhất của nhau, và theo (P3.3) phải nặng bằng nhau.
Nhóm chỉ lưu một cạnh cho cặp đó ([mở 3a]), nên không bao giờ tạo chu trình. Đây là lý do cắt L cạnh cho đúng L + 1 cụm.

**(c) Mọi kết nối đều là cạnh của cây khung nhỏ nhất (MST) của X** (khi các khoảng cách đôi một khác nhau).
Mỗi kết nối là cạnh ngắn nhất nối cụm Γᵢ với phần còn lại; theo tính chất lát cắt (cut property), cạnh đó thuộc MST.
Kết hợp với (b), **G sau khi gộp chính là MST**, giống single-link. Nhưng hai thuật toán khác nhau ở chỗ quan trọng:
- **D** của mọi kết nối = bình phương độ dài các cạnh MST, nên tập D giống hệt single-link.
- **M** thì khác: nó phụ thuộc vào *thứ tự* gộp do (P3.3) quyết định. Ví dụ ở mục 5: cạnh B – C (d = 4) được thêm ở tầng 2 với M = 20 thay vì ở tầng 1 với M = 6.
- Hệ quả cho cài đặt: bản dữ liệu lớn (C05) có thể dựng MST trước bằng đồ thị kNN + Borůvka, sau đó chỉ cần tính lại thứ tự gộp và M.
  Đây cũng là chỗ để giải thích độ phức tạp ở P06.

**(d) Bất biến với phép co giãn đều** (với khoảng cách Euclid; cosine vốn không phụ thuộc độ dài vector). Nếu nhân mọi đặc trưng với cùng một số c > 0 thì mọi D nhân c², M không đổi, nên τ nhân c².
Thứ tự TSCL, tỉ số τ̇ᵢ/τ̇ᵢ₊₁ và các phép so sánh với trung bình (Large_C, Halo_C) đều không đổi, nên kết quả phân cụm không đổi.
Nhưng TC **không** bất biến khi co giãn từng đặc trưng một cách khác nhau, nên cách chuẩn hóa dữ liệu phải được ghi lại cho từng dataset (C02).

**(e) Vì sao dùng D = d² mà không dùng d.** Bình phương làm khoảng cách có trọng số lớn hơn khối lượng trong τ, đúng tinh thần r² của định luật hấp dẫn.
Bài báo không so sánh với lựa chọn khác; thay d² bằng d là một biến thể có thể đưa vào ablation (T05).

## 7. Điều cần nêu trong báo cáo (mục 3.1–3.3, việc R03)

- Định nghĩa (P3.1)–(P3.7) kèm ví dụ ở mục 5 (vẽ lại bằng code của nhóm, không chép hình bài báo).
- Các lựa chọn của nhóm: khoảng cách cho từng bộ (Euclid hoặc cosine, mục 2), chọn chỉ số nhỏ nhất khi hòa, không lưu cạnh trùng, gộp đến 1 cụm.
- Tính chất (b) và (c) như phần phân tích riêng của nhóm.
