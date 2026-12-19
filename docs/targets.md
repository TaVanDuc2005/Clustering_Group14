# K06: Dataset và số liệu cần tái hiện

Nguồn số: Table 2, 3A, 3B, 4 của bài báo (`paper/paper.pdf`, trang 9–10 theo số in trên trang).
Bản máy đọc được, đủ 20 thuật toán: [`results/paper_targets.csv`](../results/paper_targets.csv).

> **Lưu ý về phiên bản.** `paper/paper.pdf` là **bản thảo** (17 trang, đầu trang còn ghi "JOURNAL NAME, MANUSCRIPT ID", abstract trùng bản TechRxiv [10.36227/techrxiv.19691914](https://doi.org/10.36227/techrxiv.19691914.v2)), không phải bản in trên TPAMI (14 trang, tr. 5336–5349, abstract khác).
> Mọi số mục tiêu, số bảng và số trang trong file này lấy từ bản thảo. Thực nghiệm ở bản in có thể khác: script công bố của tác giả chạy thêm YTF, MNIST 70k, CMU-PIE 11k, Reuters và tính thêm AMI, những thứ không có trong bản thảo.
> Nhóm chưa đọc được bản in (phải trả phí), nên T01, T02 so với số của bản thảo. Báo cáo phải ghi rõ điều này; nếu có bản in thì đối chiếu lại bảng số và công thức.

## 1. Phạm vi: Core

Đề bài cho chọn Full (mọi thực nghiệm chính) hoặc Core (ít nhất 2 thực nghiệm quan trọng nhất, trong đó có bảng hoặc hình so sánh chính; phần còn lại thay bằng ablation hoặc thí nghiệm tự thiết kế).
**Nhóm chọn Core**, vì ba bộ của bài không có đủ dữ liệu hoặc quá nặng (mục 3), và mục 3.5–3.6 của bài cần thêm hơn 60 bộ dữ liệu.

| Thí nghiệm | Tái hiện | Việc | Số bộ |
|---|---|---|---:|
| 1. Dữ liệu tổng hợp 2D | Table 3A (NMI), 3B (ACC), 4 (số cụm) – phần tổng hợp | T01 | 9 |
| 2. Dữ liệu thực | Table 3A, 3B, 4 – phần dữ liệu thực | T02 | 8 |
| Thay phần còn lại | Ablation và dataset mới | T05, T06 | |

Table 3 là bảng so sánh chính của bài, nên yêu cầu của Core được đáp ứng.
Không làm: Table 5 và Fig. 8 (thời gian chạy, phụ thuộc máy), Table 6 (so với deep clustering), mục 3.5 (56 bộ ở phụ lục).

## 2. Số liệu mục tiêu (cột TC của bài)

K = số cụm thật; K_TC = số cụm TC tự tìm (Table 4).

**Thí nghiệm 1, khoảng cách Euclid**

| Dataset | File | n | d | K | K_TC | NMI | ACC |
|---|---|---:|---:|---:|---:|---:|---:|
| Highly overlapping | `data1.txt` | 5000 | 2 | 15 | 15 | 0,9568 | 0,9714 |
| FLAME | `data2.txt` | 240 | 2 | 2 | 2 | 1,0000 | 1,0000 |
| Spectral-path | `data3.txt` | 312 | 2 | 3 | 3 | 1,0000 | 1,0000 |
| Unbalanced | `data4.txt` | 2000 | 2 | 3 | 3 | 1,0000 | 1,0000 |
| Noisy | `data5_nolabel.txt` | 4000 | 2 | 5 | 5 | không có nhãn | không có nhãn |
| Heterogeneous geometric | `data6.txt` | 400 | 2 | 3 | 3 | 1,0000 | 1,0000 |
| Multi-objective 1 | `data7.txt` | 1000 | 2 | 4 | 4 | 1,0000 | 1,0000 |
| Multi-objective 2 | `data8.txt` | 1000 | 2 | 4 | 4 | 1,0000 | 1,0000 |
| Multi-objective 3 | `data9.txt` | 1500 | 2 | 6 | 6 | 0,9925 | 0,9980 |

**Thí nghiệm 2**

| Dataset | File | n | d | K | K_TC | NMI | ACC | Khoảng cách |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Shuttle | `shuttle_withlabel.txt` | 58000 | 9 | 7 | 4 | 0,6389 | 0,9063 | cosine |
| RNA-seq | `RNA_withlabel.txt` | 801 | 20531 | 5 | 5 | 0,9948 | 0,9988 | cosine |
| Haberman | `haberman_withlabel.txt` | 306 | 3 | 2 | 3 | 0,0847 | 0,7549 | cosine |
| Zoo | `zoo_withlabel.txt` | 101 | 16 | 7 | 6 | 0,8988 | 0,9208 | cosine |
| Atom | `atom_withlabel.txt` | 800 | 3 | 2 | 2 | 1,0000 | 1,0000 | Euclid |
| Soybean | `soybean_withlabel.txt` | 47 | 21 (bài ghi 35) | 4 | 4 | 1,0000 | 1,0000 | cosine |
| Cell-track | `celltrack_withlabel.txt` | 40 | 40 | 2 | 2 | 0,4592 | 0,8750 | Euclid (xem mục 4) |
| CMU-PIE | `cmupie_withlabel.txt` | 2856 | 1024 | 68 | 68 | 1,0000 | 1,0000 | cosine |

Bài chỉ báo cáo NMI và ACC. Đề yêu cầu ít nhất 3 độ đo, nên nhóm báo thêm **ARI** (không có số của bài để so).
Noisy không có nhãn: so số cụm, kèm Silhouette, DBI và CH.

Quy ước tính:

- NMI dùng trung bình nhân √(H(U)·H(V)), đúng mặc định của `src/metrics.py` và cách tính trong file `nmi.m` của tác giả.
- Độ lệch tương đối = (nhóm − bài) / bài × 100%.
- Tính trên nhãn φ (mọi điểm đều có cụm), không bỏ điểm nhiễu.

## 3. Nguồn dữ liệu

Tác giả công bố dữ liệu của bài, link trong README của <https://github.com/JieYangBruce/TorqueClustering>:
file `ALLdatasets_txt.tar` (5,1 GB), [Google Drive](https://drive.google.com/file/d/1cPz7KvnLCPx-j6nWOl-juOMTtIWlmW3Y/view).
Dùng bản này thay vì tải từ từng nguồn gốc, vì một số bộ đã được tiền xử lý mà bài không nêu (Zoo, Soybean và Shuttle đã đổi thang đo).

Lưu ý cho C02:

- Trong tar có sẵn vị trí từng file, và Google Drive cho tải theo đoạn byte. Nên **chỉ tải các file cần dùng** (khoảng 116 MB cho cả 17 bộ, riêng RNA-seq 103 MB), không cần tải cả 5,1 GB.
- File là CSV, cột cuối là nhãn; riêng `data5_nolabel.txt` không có nhãn.
- Không commit dữ liệu vào repo. Tác giả không ghi giấy phép riêng cho dữ liệu, nên cũng không tự đăng lại lên Hugging Face khi chưa hỏi thầy.

SHA-256 (tải ngày 18/12/2026):

| File | Byte | SHA-256 |
|---|---:|---|
| `data1.txt` | 86607 | `6abb0f6d123a5eec223be723f056f1348a64cfd3237aeda0c3e10c8898f353a6` |
| `data2.txt` | 3127 | `69489598682d18b0c70aaef33b41e197689077bda1200415b72088a0b5687a94` |
| `data3.txt` | 4200 | `96a971495c5c0b4f772e449587f932f2b94af67b2ddd660c080b15d2e4218820` |
| `data4.txt` | 44289 | `8f73c7772dc4fa51fded1e5fb7bb511557cea125e18e17e83748b01c58cfe398` |
| `data5_nolabel.txt` | 66725 | `2443593ffc96371f84dfbb265d9ee13efbecb2d8ea512b0f892d465dd33c8bdc` |
| `data6.txt` | 6185 | `db35b3f22ca1c706406ae9160480c04f99c405da639073bc8676d33a66e5fc0f` |
| `data7.txt` | 22026 | `ec53b17fe2f51307197a820e72edbd05f7fa496dd61675c5e261484a003c1a62` |
| `data8.txt` | 21905 | `318065c0d8e25d37bc02102acf9363e80c15c55ade10ca9e6c3063690ab1173e` |
| `data9.txt` | 29622 | `ab3a00ff7972185c19a6abf509fc1302966665af0fc3298fa33d753746c4197f` |
| `shuttle_withlabel.txt` | 3475712 | `a2d2682d3df0841ced5587a3067fe7137b2ef906e07581f984ecd07699b0fce5` |
| `RNA_withlabel.txt` | 102538830 | `d325f25b64b885701b60419741b7dcb9d08d0f17d0fbb94fdf1910d7fc03fb82` |
| `haberman_withlabel.txt` | 3103 | `b4b7a32586a5668f9f4d6dc8be9d1bc8cd4822523affb1f6b5bfc350681ef3e2` |
| `zoo_withlabel.txt` | 14469 | `b831b790ff016d92afa732c41fc8e0ea6c5ea26ac223de50a7736d5816b910a5` |
| `atom_withlabel.txt` | 19684 | `a3fddceace2446c943a090c6460c177ffad08f0192dba9affaa0f643d9210367` |
| `soybean_withlabel.txt` | 10479 | `a93a695b96d0005272ea840cb70f24a9e7696e4f6798ddf3334ed746b54dc6a2` |
| `celltrack_withlabel.txt` | 16279 | `646ed5a3a91de9a1190823126af987981cf3b1df8dc9919f4043d98ba7d0ff10` |
| `cmupie_withlabel.txt` | 9546513 | `0183bf99d12b270014433702692359c376a9bc2b49e081639ec46ef98f8eb2f9` |

**Ba bộ không đưa vào phạm vi:**

| Dataset | Lý do |
|---|---|
| MNIST | Table 2 ghi 10000 × 4096 (đặc trưng trích sẵn), nhưng tác giả chỉ công bố bản 70000 × 3 sau UMAP. Đây là dữ liệu khác, nên không so với số của bài được. |
| OFD-F100 | Không có trong bộ dữ liệu công bố, và bài dùng độ tương đồng riêng (Ref. [61]), không phải Euclid hay cosine. |
| COIL-100 | 7200 × 49152, file txt 2,8 GB. Để dành, làm thêm nếu còn thời gian (mục tiêu: NMI 0,9720, ACC 0,8633, K_TC 129). |

**Lưu ý cho T06:** dataset mới phải nằm ngoài bài. Mục 3.5 của bài dùng thêm 56 bộ. Trong thư mục `supplement data` của tác giả có:

- dữ liệu hình học: 2d-10c, 2d-20c-no0, 2d-4c-no4, D31, DS-850, R15, banana, chainlink, cluto58k, compound, diamond9, ds4c2sc8, insect, longsquare, lsun, s1, s2, s3, s4, square4, tetra, triangle2, wingnut, zelnik2, zelnik3, zelnik4, zelnik5;
- dữ liệu biểu hiện gen: alizadeh-2000-v2, alizadeh-2000-v3, armstrong-2002-v2, bittner-2000, golub-1999-v1, gordon-2002, laiho-2007, lapointe-2004-v1, liang-2005, nutt-2003-v3, pomeroy-2002-v1, shipp-2002-v1, tomlins-2006-v2, tomlins-2006, west-2001;
- `samdata1` (không rõ tên gốc).

Table 6 còn dùng COIL-20, COIL-40, UMIST, FRGC và Pendigits; script của tác giả chạy thêm YTF, MNIST 70k và Reuters. Không chọn các bộ này.

## 4. Chạy thử để kiểm tra mục tiêu có đạt được không

Chạy bằng `src/` của nhóm tại commit `9964a7c`. Đây là chạy thử để chốt phạm vi; số chính thức lấy từ T01 và T02.
Ô ghi **khớp** khi K, NMI và ACC đều trùng bài đến 4 chữ số (Noisy chỉ xét K).

| Dataset | `all` + paper (mặc định hiện tại) | `layer>=1` + paper | `all` + P7a | `layer>=1` + P7a |
|---|---|---|---|---|
| Highly overlapping | khớp | khớp | khớp | khớp |
| FLAME | K=64 | khớp | K=9 | khớp |
| Spectral-path | khớp | khớp | khớp | khớp |
| Unbalanced | K=1998 | khớp | khớp | khớp |
| Noisy | K=3999 | khớp | khớp | khớp |
| Heterogeneous geometric | khớp | khớp | khớp | khớp |
| Multi-objective 1, 2 | khớp cả hai | khớp cả hai | khớp cả hai | khớp cả hai |
| Multi-objective 3 | khớp | khớp | khớp | K=4 |
| Shuttle | K=7; 0,5165 / 0,8252 | K=7; 0,5165 / 0,8252 | K=3; 0,5564 / 0,9057 | K=3; 0,5564 / 0,9057 |
| RNA-seq | khớp | khớp | khớp | khớp |
| Haberman | K=280 | K=95 | khớp | K=2; 0,0909 / 0,7680 |
| Zoo | K=59 | K=6; 0,8913 / 0,9109 | K=6; 0,8913 / 0,9109 | K=5; 0,8770 / 0,8812 |
| Atom | khớp | khớp | khớp | khớp |
| Soybean | khớp | khớp | khớp | khớp |
| Cell-track | khớp | khớp | khớp | khớp |
| CMU-PIE | khớp | khớp | K=64; 0,9894 / 0,9412 | K=16; 0,7819 / 0,2353 |
| **Số bộ khớp / 17** | **11** | **14** | **13** | **12** |

(Các cặp số là NMI / ACC. P7b giống P7a ở cột `all`, trừ Shuttle: K=7, 0,5165 / 0,8252.)

Dòng Shuttle là số chạy thử ban đầu. Từ PR #16, `torque_large.py` xử lý khoảng cách bằng nhau theo cách không phụ thuộc máy, nên Shuttle với `paper` ra K=3; 0,5564 / 0,9057, giống cột P7a. Số bộ khớp không đổi.

Nhận xét:

1. **Bài không nêu khoảng cách dùng cho dữ liệu thực.** Các bộ ghi "cosine" ở mục 2 lấy theo file `TorqueClustering_Run.m` của tác giả (chỉ đọc để biết cấu hình, không chép code). Khoảng cách ảnh hưởng rất lớn: RNA-seq với Euclid ra 84 cụm, CMU-PIE ra 2852 cụm (`all` + paper).
2. **Cell-track:** script của tác giả dùng cosine, nhưng cosine cho 0,5466 / 0,9000, còn Euclid cho đúng số của bài. **Atom** không có trong script; Euclid khớp, cosine thì sai hẳn. Hai lựa chọn này do nhóm suy ra từ kết quả, phải nói rõ trong báo cáo.
3. **Zoo** lệch đúng 1 mẫu (92/101 so với 93/101). Bộ này có 42 dòng trùng và nhiều khoảng cách bằng nhau, nên có thể do cách xử lý hòa; chưa xác nhận.
4. **Haberman** có 23 dòng trùng, chỉ khớp với `all` + P7a. **Shuttle** chưa cấu hình nào khớp ở thứ tự dòng gốc, và kết quả đổi khi đảo thứ tự dòng (`docs/C05_du_lieu_lon.md` mục 6). Haberman và Zoo thì không đổi. Nguyên nhân để lại cho T04 và C06.
5. FLAME cũng có nhiều khoảng cách bằng nhau: cấu hình `all` đổi kết quả (64 hoặc 65 cụm) chỉ vì cách làm tròn khi tính khoảng cách. `layer>=1` không bị.

## 5. Các điểm nhóm đã chốt cho T01 và T02

1. **Cấu hình chính** (Hy đã đồng ý ở PR #11). Dùng `candidate="layer>=1"` + `cut_policy="paper"` cho bảng kết quả chính: khớp nhiều nhất (14/17), giữ nguyên Eq. (6), và đúng với Table 1 của bài (không liệt kê kết nối giữa các mẫu đơn). Mặc định của hàm vẫn là `"all"`, nên notebook phải truyền tham số này rõ ràng (`docs/notation.md` mục 3).
2. **Một cấu hình cho mọi bộ.** Không chọn cấu hình tốt nhất cho từng bộ. Các cấu hình còn lại đưa vào ablation T05. Vì đề xuất trên được chọn sau khi đã xem số của bài, báo cáo phải nói rõ điều đó.
3. **Cosine cho dữ liệu lớn.** Đã xong ở PR #14: `torque_clustering_large(X, metric="cosine")`, xem `docs/C05_du_lieu_lon.md` mục 6.
