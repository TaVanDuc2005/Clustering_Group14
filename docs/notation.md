# K05 – Bảng ký hiệu chung và các quyết định cài đặt

Nguồn duy nhất: Yang & Lin, *Autonomous clustering by fast find of mass and distance peaks*, IEEE TPAMI 47(7), 2025
(`paper/paper.pdf`), §2.1–2.5, Eq. (1)–(10), Algorithm 1. Mọi code, ghi chú và báo cáo dùng đúng các ký hiệu dưới đây.
Phần 3 và 4 là đề xuất của Văn Đức (chủ trì K05); thành viên nào không đồng ý thì comment trong PR trước khi merge.

## 1. Bảng ký hiệu

| Ký hiệu | Tên trong code | Ý nghĩa |
|---|---|---|
| X = {x₁, …, xₙ}, xⱼ ∈ ℝᵈ | `X`, `n`, `d` | Tập dữ liệu n mẫu, d chiều |
| d(xⱼ, xₖ) | `dist` | Khoảng cách giữa hai mẫu: Euclid hoặc cosine (1 − cos), tùy dataset; xem cột `metric` trong `src/data.py`. Bài báo không nêu dùng khoảng cách nào |
| ℓ = 0, 1, 2, … | `layer` | Chỉ số tầng gộp; tầng 0 là tầng mỗi mẫu là một cụm |
| Γ = {Γ₁, …, Γₘ} | `labels` (nhãn cụm của từng mẫu) | Tập cụm ở tầng hiện tại |
| θᵢ = \|Γᵢ\| | `mass` | Khối lượng của cụm Γᵢ = số mẫu nó chứa |
| d(Γᵢ, Γⱼ) = min d(x, y), x ∈ Γᵢ, y ∈ Γⱼ | `dist_cluster` | Khoảng cách giữa hai cụm (single-link) |
| Γᵢᴺ, θᵢᴺ | `nn`, `mass_nn` | Cụm gần Γᵢ nhất và khối lượng của nó |
| Γᵢ → Γᵢᴺ nếu θᵢ ≤ θᵢᴺ | | Quy tắc gộp, Eq. (1): chỉ nối cụm vào láng giềng gần nhất **không nhẹ hơn** nó |
| G | `src`, `dst` | Đồ thị liên kết: đỉnh là mẫu, cạnh là các kết nối đã sinh ra |
| Γ ← CC(G) | `components()` | Eq. (2): cụm mới là các thành phần liên thông của G |
| Cᵢ | chỉ số `i` | Kết nối thứ i (một cạnh của G) |
| (src[i], dst[i]) | `src`, `dst` | Cặp mẫu gần nhất giữa hai cụm mà Cᵢ nối |
| Mᵢ = θᵢ · θᵢᴺ | `M` | Eq. (3): tích khối lượng hai cụm ở hai đầu, tính **tại tầng sinh ra Cᵢ** |
| Dᵢ = d(Γᵢ, Γᵢᴺ)² | `D` | Eq. (4): bình phương khoảng cách giữa hai cụm |
| τᵢ = Mᵢ · Dᵢ | `tau` | Eq. (5): torque của kết nối |
| TSCL; Ċᵢ, τ̇ᵢ | `order` | Danh sách kết nối sắp giảm dần theo τ; Ċᵢ, τ̇ᵢ là phần tử thứ i và torque của nó |
| mean_M, mean_D, mean_τ, mean_D/M | | Trung bình trên **mọi** kết nối candidate. **mean_D/M là trung bình của các tỉ số Dᵢ/Mᵢ** (Eq. 10: "mean value of all D/M"), *không phải* mean_D / mean_M; `halo_mask()` tính đúng như vậy. Hai cách cho số cạnh halo khác nhau (49 so với 77 trên blobs seed 0, theo Hy) |
| Large_C | `large_connections()` | Eq. (7): τ ≥ mean_τ, M ≥ mean_M, D ≥ mean_D |
| Top_Cᵢ = {Ċ₁, …, Ċᵢ} | | Eq. (8): i kết nối đầu của TSCL |
| ωᵢ = \|Top_Cᵢ ∩ Large_C\| / \|Large_C\| | `omega` | Eq. (9): tỉ lệ Large_C đã nằm trong i kết nối đầu |
| TGapᵢ = ωᵢ · τ̇ᵢ / τ̇ᵢ₊₁ (τ̇ᵢ₊₁ ≠ 0) | `tgap` | Eq. (6): torque gap |
| L = argmaxᵢ TGapᵢ | `L` | Số kết nối bất thường; cắt Ċ₁…Ċ_L cho ra L + 1 cụm |
| φ = {φ₁, …, φ_{L+1}} | `CutResult.labels` | Phân hoạch cuối cùng (Algorithm 1, dòng 16) |
| Halo_C | `halo_mask()` | Eq. (10): M ≤ mean_M, D ≥ mean_D, D/M ≥ mean_D/M |
| cluster halo | `CutResult.halo_labels` → nhãn `-1` | Điểm nhiễu tách ra sau khi cắt thêm Halo_C (dòng 17–18); `halo_labels` là thành phần liên thông thô, C04 đổi sang nhãn `-1` theo [mở 4] |
| K | `n_clusters` | Số cụm cho trước (tuỳ chọn, §3.3.2): bỏ TGap, cắt K − 1 kết nối có τ lớn nhất |

Quy ước viết: dùng θ cho khối lượng (không dùng m), τ cho torque, chỉ số trên ᴺ cho "láng giềng gần nhất".
Trong báo cáo, mỗi công thức được đánh số theo thứ tự của báo cáo, kèm chú thích "(Eq. k trong [1])".

## 2. Thuật toán viết lại bằng lời của nhóm

1. **Gộp (C03, dòng 3–11).** Ban đầu mỗi mẫu là một cụm, θᵢ = 1. Lặp: với mỗi cụm Γᵢ tìm cụm gần nhất Γᵢᴺ;
   nếu θᵢ ≤ θᵢᴺ thì thêm kết nối Γᵢ → Γᵢᴺ vào G và ghi lại M, D, tầng ℓ; tính thành phần liên thông của G để có tầng cụm mới.
2. **Cắt bất thường (C04, dòng 12–16).** Tính τ, sắp TSCL, tính TGap, chọn L, bỏ L cạnh đầu TSCL khỏi G, lấy thành phần liên thông → φ.
3. **Nhiễu (C04, dòng 17–18).** Bỏ thêm các cạnh thuộc Halo_C, lấy thành phần liên thông → tách các tiểu cụm halo.

Mỗi tầng luôn sinh ít nhất một kết nối (cụm có θ nhỏ nhất luôn thỏa Eq. 1), nên vòng lặp chắc chắn kết thúc.

## 3. Chốt các điểm bài báo chưa rõ ([mở 1–4] trong `docs/P05_tu_dong_chon_cum.md`)

| Mục | Quyết định | Lý do |
|---|---|---|
| **[mở 1]** Kết nối ở tầng 0 (giữa các mẫu đơn) | Luôn lưu vào G và vào mảng M, D (kèm `layer = 0`). **Thí nghiệm chính (T01, T02) dùng `candidate="layer>=1"`**, giống Bảng 1 của bài. Mặc định của hàm vẫn là `"all"` (mọi kết nối, đúng Algorithm 1 dòng 9 và phần độ phức tạp "n − 1 kết nối"), dùng làm biến thể trong ablation T05. | Cấu hình chính được nhóm chốt ở PR #11, **sau khi đã xem số của bài**: khớp 14/17 bộ, so với 11/17 của `"all"` (`docs/targets.md` mục 4). Báo cáo phải nói rõ điều này. C06 so kết quả với code gốc để kiểm tra lựa chọn này. Nếu lệch, nhóm ghi vào phần phân tích sai lệch T04. |
| **[mở 2]** Điều kiện dừng | Gộp đến khi **còn đúng 1 cụm**. G khi đó là cây khung n − 1 cạnh, nên cắt L cạnh luôn cho đúng L + 1 cụm. | Khớp §2.1 và Hình 2E. Dừng ở 2 cụm (dòng 5) làm sai công thức "L + 1 cụm". **Hạn chế:** TGap (Eq. 6) luôn chọn một vị trí i ≥ 1, nên L ≥ 1 và thuật toán không bao giờ trả về đúng 1 cụm (trừ khi không có TGap hợp lệ, P1). Xem mục 5. |
| **[mở 3]** Các trường hợp hòa | (a) Hai cụm cùng khối lượng là láng giềng gần nhất của nhau: chỉ lưu **một** kết nối cho cặp đó. (b) Nhiều láng giềng cách đều: chọn cụm có chỉ số nhỏ nhất. (c) Hòa khi sắp τ, hòa TGap, τ̇ᵢ₊₁ = 0, Large_C rỗng: dùng các chính sách P1–P6, định nghĩa trong docstring đầu file `src/torque_cut.py` (mục "CHÍNH SÁCH NHÓM TỰ CHỌN"). Báo cáo và ablation dùng đúng tên P1–P6 đó; chính sách mới đánh số tiếp từ P7 (mục 5), chọn qua tham số `cut_policy` = `"paper"` (mặc định) | `"p7a"` | `"p7b"` của `torque_cut` và `torque_clustering`. | Không lưu trùng thì G vẫn là cây. Các quy tắc chọn theo chỉ số giúp kết quả tái lập được. |
| **[mở 4]** Nhiễu và cách tính metric | Trong mỗi cụm φₖ, thành phần lớn nhất sau khi cắt Halo_C là lõi; các thành phần còn lại là halo, nhãn `-1`. **Bảng kết quả chính tính ACC/NMI/ARI trên φ** (mọi điểm đều có nhãn cụm). Bảng phụ báo số điểm halo và metric khi loại điểm halo (`exclude_noise=True` trong `src/metrics.py`). | Bài báo so sánh trên phân hoạch cuối; tách bảng phụ để không trộn hai cách tính. |

Mọi quyết định trong bảng này phải được nhắc lại trong mục Method của báo cáo (R03/R04) như lựa chọn của nhóm, không phải của bài báo.

## 4. Interface C03 → C04 (xác nhận đề xuất của Khang Hy)

C03 (`src/torque.py`) trả về đúng đầu vào mà `torque_cut()` cần:

```python
tree = build_tree(X)            # C03
# tree.n_nodes : int            -- n
# tree.src, tree.dst : int[E]   -- cặp mẫu gần nhất của hai cụm được nối
# tree.M, tree.D : float[E]     -- Eq. (3)-(4), tính tại tầng sinh ra kết nối
# tree.layer : int[E]           -- tầng ℓ sinh ra kết nối (0 = mẫu đơn)
# E = n - 1 (cây khung, theo [mở 2] và [mở 3a])

result = torque_cut(tree.n_nodes, tree.src, tree.dst, tree.M, tree.D,
                    candidate=None,       # [mở 1]: mặc định mọi kết nối
                    cut_policy="paper")   # [mở 3c]: "p7a" | "p7b" cho ablation T05
```

Hàm tiện dụng `torque_clustering(X, n_clusters=None, candidate="all", cut_policy="paper")` trong `src/torque.py` gọi hai bước trên và trả về `labels` (φ) và `labels_noise` (φ, riêng điểm halo mang nhãn `-1` theo [mở 4]).
Bản dữ liệu lớn (C05): `build_tree_large(X, k=10)` và `torque_clustering_large(X, ...)` trong `src/torque_large.py`, cùng interface, chỉ thay cách tìm cụm gần nhất (kNN + MST). Khi có khoảng cách bằng nhau, kết quả có thể khác `build_tree`; xem `docs/C05_du_lieu_lon.md` mục 2.

## 5. Kiểm tra sau khi cài C03 (dữ liệu tổng hợp, 100 seed mỗi bộ)

Số lần ra **đúng K** trên 100 seed (`torque_cut` với `n_clusters = L + 1`, L chọn theo từng chính sách).
Bản đầu của mục này dùng 20 seed và kết luận nghiêng về `layer>=1`; Hy chạy lại với nhiều seed hơn và bộ mất cân bằng
(review PR #4) cho thấy chênh lệch ở blobs chỉ là nhiễu thống kê, nên bảng được thay bằng bộ thử rộng hơn dưới đây.

| Bộ dữ liệu (sklearn) | `"all"` (mặc định) | `"layer>=1"` | `"all"` + P7a | `"all"` + P7b |
|---|---:|---:|---:|---:|
| make_blobs 3 cụm, 300 điểm, std 0,6 | 80 | 80 | 81 | 81 |
| make_blobs 5 cụm, 500 điểm, std 0,8 | 39 | 40 | 37 | 37 |
| make_moons 300 điểm, noise 0,05 | 88 | **100** | **100** | **100** |
| make_blobs mất cân bằng 200/50/10, std 0,7 | 40 | 29 | **44** | **44** |
| **Tổng (trên 400)** | 247 | 249 | **262** | **262** |

Bổ sung (10 seed): 3 blobs + 30 điểm nhiễu đều: `"all"` bắt 79% nhiễu, báo nhầm 1%; `"layer>=1"` chỉ bắt 55%.
1 blob 200 điểm (đúng phải là 1 cụm): `"all"` ra 194–199 cụm; `"all"` + P7 ra 7–18 cụm.

- **Cập nhật 18/12/2026:** thực nghiệm chính T01, T02 dùng `candidate="layer>=1"` + `cut_policy="paper"` (nhóm đã thống nhất ở PR #11, lý do ở `docs/targets.md` mục 4 và 5).
  Mặc định của hàm vẫn là `"all"`, nên notebook phải truyền tham số này rõ ràng. Nhận xét dưới đây dựa trên dữ liệu tự sinh.
- **Giữ mặc định `candidate="all"`.** Tổng số lần đúng K gần như bằng `"layer>=1"` (247 so với 249), tốt hơn rõ trên bộ mất cân bằng
  (40 so với 29) và bắt nhiễu tốt hơn nhiều. Lý do: với `"layer>=1"`, các cạnh tầng 0 (mọi điểm nối vào láng giềng gần nhất) không bao giờ bị cắt,
  nên điểm ngoại lai và cụm nhỏ không tách ra được.
- **Lỗi đuôi TSCL của `"all"`:** cuối TSCL có các cặp điểm gần như trùng nhau, τ cỡ 10⁻⁵; tỉ số τ̇ᵢ/τ̇ᵢ₊₁ giữa hai số rất nhỏ có thể lớn hơn mọi tỉ số
  ở đầu danh sách trong khi ωᵢ = 1, nên TGap chọn L ≈ n − 1 (ví dụ moons seed 11, 17, 18 ra 299 cụm; xem test `xfail` trong `tests/test_torque.py`).
- **P7: đề xuất mở rộng của nhóm, dành cho ablation T05, CHƯA bật làm mặc định** (Khang Hy quyết định khi làm C04). Hai biến thể:
  - **P7a:** chỉ xét vị trí cắt i mà Ċᵢ ∈ Large_C.
  - **P7b:** chỉ xét i ≤ vị trí cuối cùng của một phần tử Large_C trong TSCL (nhẹ hơn: chỉ cần một chỉ số).
  - Không có vị trí hợp lệ thì quay về Eq. (6) gốc. Trên bộ thử trên, P7a và P7b cho kết quả giống hệt nhau và tốt nhất (262/400),
    chủ yếu nhờ hết lỗi đuôi; trên blobs 5 cụm thì kém hơn một chút (37 so với 39).
- **Hạn chế: không trả về được 1 cụm.** Eq. (6) luôn chọn một vị trí cắt nên L ≥ 1; bài báo không có lựa chọn "không cắt". Trên dữ liệu chỉ có
  1 cụm, kết quả luôn bị tách (P7 giảm số mảnh nhưng không sửa được). Cần ghi vào phần hạn chế của báo cáo (R06) và có test ghi nhận hành vi này.
- Mọi chính sách P1–P7 và lựa chọn `candidate` phải được nêu trong báo cáo như lựa chọn của nhóm, không phải của bài báo.
