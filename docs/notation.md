# K05 – Bảng ký hiệu chung và các quyết định cài đặt

Nguồn duy nhất: Yang & Lin, *Autonomous clustering by fast find of mass and distance peaks*, IEEE TPAMI 47(7), 2025
(`paper/paper.pdf`), §2.1–2.5, Eq. (1)–(10), Algorithm 1. Mọi code, ghi chú và báo cáo dùng đúng các ký hiệu dưới đây.
Phần 3 và 4 là đề xuất của Văn Đức (chủ trì K05); thành viên nào không đồng ý thì comment trong PR trước khi merge.

## 1. Bảng ký hiệu

| Ký hiệu | Tên trong code | Ý nghĩa |
|---|---|---|
| X = {x₁, …, xₙ}, xⱼ ∈ ℝᵈ | `X`, `n`, `d` | Tập dữ liệu n mẫu, d chiều |
| d(xⱼ, xₖ) | `dist` | Khoảng cách Euclid giữa hai mẫu |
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
| mean_M, mean_D, mean_τ, mean_D/M | | Trung bình trên **mọi** kết nối candidate |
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
| **[mở 1]** Kết nối ở tầng 0 (giữa các mẫu đơn) | Luôn lưu vào G và vào mảng M, D (kèm `layer = 0`). **Mặc định `candidate` = mọi kết nối**, đúng Algorithm 1 dòng 9 và phần độ phức tạp ("n − 1 kết nối"). Phương án `candidate = layer ≥ 1` (giống Bảng 1) giữ làm một biến thể trong ablation T05. | Bám pseudocode là cách dễ bảo vệ nhất. C06 so kết quả với code gốc để kiểm tra lựa chọn này. Nếu lệch, nhóm ghi vào phần phân tích sai lệch T04. |
| **[mở 2]** Điều kiện dừng | Gộp đến khi **còn đúng 1 cụm**. G khi đó là cây khung n − 1 cạnh, nên cắt L cạnh luôn cho đúng L + 1 cụm. | Khớp §2.1 và Hình 2E. Dừng ở 2 cụm (dòng 5) làm sai công thức "L + 1 cụm". |
| **[mở 3]** Các trường hợp hòa | (a) Hai cụm cùng khối lượng là láng giềng gần nhất của nhau: chỉ lưu **một** kết nối cho cặp đó. (b) Nhiều láng giềng cách đều: chọn cụm có chỉ số nhỏ nhất. (c) Hòa khi sắp τ, hòa TGap, τ̇ᵢ₊₁ = 0, Large_C rỗng: dùng P1–P6 trong `src/torque_cut.py`. | Không lưu trùng thì G vẫn là cây. Các quy tắc chọn theo chỉ số giúp kết quả tái lập được. |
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
                    candidate=None)  # [mở 1]: mặc định mọi kết nối
```

Hàm tiện dụng `torque_clustering(X, n_clusters=None)` trong `src/torque.py` gọi hai bước trên và trả về `labels` (φ) và `labels_noise` (φ, riêng điểm halo mang nhãn `-1` theo [mở 4]).
Bản dữ liệu lớn (C05) dùng cùng interface, chỉ thay cách tìm cụm gần nhất (đồ thị kNN + MST).

## 5. Kiểm tra sau khi cài C03 (dữ liệu tổng hợp, 20 seed mỗi bộ)

Chạy `torque_clustering()` với hai lựa chọn [mở 1] và một chính sách đề xuất thêm cho C04:

| Bộ dữ liệu (sklearn) | `candidate="all"` | `candidate="layer>=1"` | `"all"` + P7 (đề xuất) |
|---|---|---|---|
| make_blobs 3 cụm, std 0,6 | đúng K 17/20, ARI 0,906 | 18/20, ARI 0,955 | 18/20, ARI 0,955 |
| make_blobs 5 cụm, std 0,8 | 8/20, ARI 0,768 | 7/20, ARI 0,750 | 8/20, ARI 0,768 |
| make_moons, noise 0,05 | 17/20, ARI 0,850 | 20/20, ARI 1,000 | 20/20, ARI 1,000 |
| 3 blobs + 30 điểm nhiễu đều (10 seed) | bắt 79% nhiễu, báo nhầm 1% | bắt 55% nhiễu, báo nhầm 0% | (bước halo không đổi so với "all") |

- **Lỗi của "all":** ở cuối TSCL có các cặp điểm gần như trùng nhau, τ cỡ 10⁻⁵. Tỉ số τ̇ᵢ/τ̇ᵢ₊₁ giữa hai số rất nhỏ có thể lớn hơn mọi tỉ số ở đầu danh sách, trong khi ωᵢ = 1. TGap khi đó chọn L ≈ n − 1 (blobs seed 0 và moons seed 11, 17, 18 ra 299 cụm).
- **Nhược điểm của "layer>=1":** ở tầng 0 mọi điểm đều nối vào láng giềng gần nhất, nên với lựa chọn này điểm ngoại lai không bao giờ bị cắt ra làm nhiễu.
- **Đề xuất P7 cho C04 (Khang Hy quyết định):** chỉ xét vị trí cắt i mà Ċᵢ ∈ Large_C, vì kết nối bất thường cuối cùng bị cắt phải là kết nối "lớn" theo đúng tinh thần Eq. (7). Nếu không có vị trí hợp lệ thì quay lại Eq. (6) gốc.
  P7 giữ được mặc định "all" (bám Algorithm 1, bắt nhiễu tốt) mà không còn lỗi đuôi. Đây là lựa chọn của nhóm, phải ghi vào báo cáo và đưa vào ablation (T05).
