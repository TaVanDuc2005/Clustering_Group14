"""Chọn cạnh bất thường (TGap) và cạnh halo của Torque Clustering (bản nháp task C04).

Chỉ cài đặt Eq. (5)-(10) và dòng 12-18 của Algorithm 1 trong bài báo TPAMI 2025
(Yang & Lin). Module KHÔNG dựng cây gộp (đó là C03, phần của Văn Đức): nó nhận
danh sách kết nối đã có (M_i, D_i và hai đầu mút của cạnh) rồi cắt.

Giao diện với C03 (đề xuất, cần Văn Đức xác nhận)
-------------------------------------------------
* Đồ thị G có ``n_nodes`` đỉnh (mẫu). Mỗi kết nối C_i là một cạnh (src[i], dst[i])
  giữa hai mẫu gần nhất của hai cụm được nối; cụm = thành phần liên thông.
* ``M[i] = θ_i·θ_i^N`` và ``D[i] = d²`` được tính lúc kết nối sinh ra (Eq. 3-4).
* ``candidate[i]`` cho biết kết nối i có tham gia thống kê (mean, TSCL, TGap, halo)
  hay không. Mặc định mọi kết nối đều tham gia. Cờ này tồn tại vì bài báo chưa rõ
  kết nối của lớp mẫu đơn có được lưu vào M_all/D_all hay không: Algorithm 1 dòng 9
  nói có, nhưng Hình 1-2 và Bảng 1 chỉ dùng kết nối từ lớp thứ hai trở đi. Kết nối
  không phải candidate vẫn nằm trong G và không bao giờ bị cắt.

CHÍNH SÁCH NHÓM TỰ CHỌN (bài báo không quy định; test/ghi chú báo cáo phải nêu rõ)
-----------------------------------------------------------------------------------
P1. TGap_i chỉ xác định khi τ̇_{i+1} ≠ 0 (đúng như Eq. 6); các i còn lại là NaN và
    bị loại khỏi argmax. Nếu không còn i hợp lệ thì L = 0 (không cắt cạnh nào).
P2. TGap lớn nhất bị hòa: lấy chỉ số i nhỏ nhất (L nhỏ nhất).
P3. Hòa khi sắp xếp τ: sắp xếp ổn định theo thứ tự ban đầu của kết nối.
P4. Large_C rỗng (|Large_C| = 0 nên ω_i không xác định): mặc định
    ``empty_large_policy="ratio_only"`` đặt ω_i = 1 (chỉ dùng tỉ số τ̇_i/τ̇_{i+1});
    ``"raise"`` ném lỗi. Số trường hợp này nên được đếm và báo cáo.
P5. So sánh với giá trị trung bình dùng dung sai tương đối 1e-12 để tránh sai số
    làm tròn khi giá trị bằng đúng trung bình.
P6. Eq. (10) được tính trên toàn bộ kết nối candidate (kể cả cạnh đã bị cắt ở bước
    trước); các cạnh cần gỡ ở bước halo là hợp của hai tập.
P7. (Đề xuất mở rộng của nhóm, dành cho ablation T05; KHÔNG phải của bài báo.) Chọn vị trí
    cắt L trong tham số ``cut_policy``. Lý do: ở cuối TSCL có các cặp điểm gần như trùng
    nhau (τ cỡ 1e-5), tỉ số τ̇_i/τ̇_{i+1} giữa hai số rất nhỏ có thể lớn hơn mọi tỉ số ở
    đầu danh sách trong khi ω_i = 1, nên TGap chọn L ≈ n - 1.
    * ``"paper"`` (mặc định): Eq. (6) nguyên văn, kèm P1-P6.
    * ``"p7a"``: chỉ xét vị trí i mà Ċ_i ∈ Large_C.
    * ``"p7b"``: chỉ xét i ≤ vị trí (đếm từ 1) của phần tử Large_C cuối cùng trong TSCL.
    Nếu Large_C rỗng, hoặc không có vị trí hợp lệ nào có TGap xác định, quay về Eq. (6)
    gốc (ghi vào ``notes``). Khi biết trước K (``n_clusters``), ``cut_policy`` không có tác dụng.
    ``AbnormalSelection.tgap`` luôn là TGap gốc theo Eq. (6); chỉ phép argmax bị giới hạn.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

_RTOL = 1e-12
CUT_POLICIES = ("paper", "p7a", "p7b")


def _ge(x, ref):
    return x >= ref - _RTOL * abs(ref)


def _le(x, ref):
    return x <= ref + _RTOL * abs(ref)


def _check_md(M, D):
    M = np.asarray(M, dtype=float)
    D = np.asarray(D, dtype=float)
    if M.ndim != 1 or M.shape != D.shape:
        raise ValueError("M và D phải là mảng 1 chiều cùng độ dài")
    if M.size and (np.any(M <= 0) or np.any(D < 0)):
        raise ValueError("cần M > 0 và D >= 0")
    return M, D


def large_connections(M, D) -> np.ndarray:
    """Large_C (Eq. 7): τ, M, D đồng thời >= trung bình tương ứng."""
    M, D = _check_md(M, D)
    tau = M * D
    return _ge(tau, tau.mean()) & _ge(M, M.mean()) & _ge(D, D.mean())


@dataclass
class AbnormalSelection:
    L: int                     # số kết nối bất thường (số cụm = L + 1 nếu G là cây)
    order: np.ndarray          # TSCL: chỉ số kết nối theo τ giảm dần
    tau_sorted: np.ndarray
    omega: np.ndarray          # ω_i, i = 1..N-1
    tgap: np.ndarray           # TGap_i, i = 1..N-1 (NaN nếu τ̇_{i+1} = 0)
    abnormal_idx: np.ndarray   # chỉ số (theo mảng đầu vào) của L kết nối bị cắt
    large_mask: np.ndarray
    notes: list = field(default_factory=list)
    cut_policy: str = "paper"


def _check_cut_policy(cut_policy):
    if cut_policy not in CUT_POLICIES:
        raise ValueError(f"cut_policy phải thuộc {CUT_POLICIES}, nhận {cut_policy!r}")


def _restrict_positions(tgap, large_in_tscl, n_large, cut_policy):
    """P7: giữ TGap ở các vị trí cắt hợp lệ, các vị trí khác đặt NaN (vị trí i = 1..N-1).

    ``large_in_tscl[j]`` cho biết phần tử thứ j+1 của TSCL có thuộc Large_C hay không.
    """
    if n_large == 0:
        return np.full_like(tgap, np.nan)
    if cut_policy == "p7a":
        valid = large_in_tscl[: tgap.size]  # Ċ_i ∈ Large_C
    else:  # "p7b"
        last = int(np.flatnonzero(large_in_tscl)[-1]) + 1  # vị trí (từ 1) của phần tử Large_C cuối
        valid = np.arange(1, tgap.size + 1) <= last
    return np.where(valid, tgap, np.nan)


def select_abnormal(
    M,
    D,
    *,
    empty_large_policy: str = "ratio_only",
    n_clusters: int | None = None,
    cut_policy: str = "paper",
):
    """Eq. (5)-(9): sắp xếp theo torque, tính TGap, cắt L kết nối đầu danh sách.

    ``n_clusters`` (tùy chọn): khi biết trước K, bài báo (§3.3.2) cho phép coi K-1
    kết nối có τ lớn nhất là bất thường thay vì dùng TGap.

    ``cut_policy`` (chính sách P7, xem docstring đầu file): ``"paper"`` | ``"p7a"`` | ``"p7b"``.
    """
    _check_cut_policy(cut_policy)
    M, D = _check_md(M, D)
    n = M.size
    tau = M * D
    order = np.argsort(-tau, kind="stable")  # P3
    ts = tau[order]
    large = large_connections(M, D) if n else np.zeros(0, bool)
    notes: list = []

    if n < 2:
        notes.append("ít hơn 2 kết nối: không có TGap, L = 0")
        return AbnormalSelection(0, order, ts, np.zeros(0), np.zeros(0), order[:0], large, notes, cut_policy)

    n_large = int(large.sum())
    if n_large == 0:
        if empty_large_policy == "raise":
            raise ValueError("Large_C rỗng: ω không xác định")
        notes.append("Large_C rỗng: dùng ω_i = 1 (chính sách P4)")
        omega = np.ones(n - 1)
    else:
        omega = np.cumsum(large[order])[: n - 1] / n_large

    num, den = ts[:-1], ts[1:]
    tgap = np.full(n - 1, np.nan)
    ok = den != 0  # Eq. (6): chỉ xác định khi τ̇_{i+1} ≠ 0
    tgap[ok] = omega[ok] * num[ok] / den[ok]

    if n_clusters is not None:
        if not 1 <= n_clusters <= n + 1:
            raise ValueError(f"n_clusters phải nằm trong [1, {n + 1}]")
        L = n_clusters - 1
        notes.append("K biết trước: cắt K-1 kết nối có τ lớn nhất (§3.3.2)")
    elif np.all(np.isnan(tgap)):
        L = 0
        notes.append("không có TGap hợp lệ: L = 0 (chính sách P1)")
    else:
        searchable = tgap
        if cut_policy != "paper":
            restricted = _restrict_positions(tgap, large[order], n_large, cut_policy)
            if np.all(np.isnan(restricted)):
                notes.append(f"{cut_policy}: không có vị trí hợp lệ, quay về Eq. (6) (chính sách P7)")
            else:
                searchable = restricted
        L = int(np.nanargmax(searchable)) + 1  # nanargmax lấy chỉ số đầu tiên khi hòa (P2)
    return AbnormalSelection(L, order, ts, omega, tgap, order[:L], large, notes, cut_policy)


def halo_mask(M, D) -> np.ndarray:
    """Halo_C (Eq. 10): M nhỏ, D lớn và D/M lớn so với trung bình."""
    M, D = _check_md(M, D)
    if M.size == 0:
        return np.zeros(0, bool)
    ratio = D / M
    return _le(M, M.mean()) & _ge(D, D.mean()) & _ge(ratio, ratio.mean())


def components(n_nodes: int, src, dst, keep) -> tuple[int, np.ndarray]:
    """Thành phần liên thông của G sau khi chỉ giữ các cạnh có keep=True (Eq. 2)."""
    src, dst, keep = np.asarray(src), np.asarray(dst), np.asarray(keep, dtype=bool)
    if src.shape != dst.shape or src.shape != keep.shape:
        raise ValueError("src, dst, keep phải cùng độ dài")
    if src.size and (src.min() < 0 or max(src.max(), dst.max()) >= n_nodes):
        raise ValueError("chỉ số đỉnh ngoài [0, n_nodes)")
    s, d = src[keep], dst[keep]
    g = coo_matrix((np.ones(s.size), (s, d)), shape=(n_nodes, n_nodes))
    n_comp, labels = connected_components(g, directed=False)
    return int(n_comp), labels


@dataclass
class CutResult:
    labels: np.ndarray         # φ: nhãn cụm sau khi cắt L cạnh bất thường
    halo_labels: np.ndarray    # nhãn thành phần sau khi cắt thêm cạnh halo ("cluster halo")
    n_clusters: int
    n_halo_components: int
    L: int
    abnormal_edges: np.ndarray  # chỉ số cạnh (theo mảng đầu vào) bị cắt ở bước 1
    halo_edges: np.ndarray      # chỉ số cạnh thuộc Halo_C
    selection: AbnormalSelection
    notes: list = field(default_factory=list)


def torque_cut(
    n_nodes: int,
    src,
    dst,
    M,
    D,
    *,
    candidate=None,
    empty_large_policy: str = "ratio_only",
    n_clusters: int | None = None,
    cut_policy: str = "paper",
) -> CutResult:
    """Dòng 12-18 của Algorithm 1 trên đồ thị G đã dựng xong.

    ``cut_policy``: cách chọn L, ``"paper"`` (mặc định) | ``"p7a"`` | ``"p7b"`` (chính sách P7).
    """
    _check_cut_policy(cut_policy)
    M, D = _check_md(M, D)
    src, dst = np.asarray(src), np.asarray(dst)
    if not (src.shape == dst.shape == M.shape):
        raise ValueError("src, dst, M, D phải cùng độ dài")
    cand = np.ones(M.size, bool) if candidate is None else np.asarray(candidate, dtype=bool)
    if cand.shape != M.shape:
        raise ValueError("candidate phải cùng độ dài với M")
    idx = np.flatnonzero(cand)

    sel = select_abnormal(
        M[idx], D[idx], empty_large_policy=empty_large_policy, n_clusters=n_clusters, cut_policy=cut_policy
    )
    removed = np.zeros(M.size, bool)
    removed[idx[sel.abnormal_idx]] = True
    n1, labels = components(n_nodes, src, dst, ~removed)  # dòng 16

    halo = np.zeros(M.size, bool)
    halo[idx[halo_mask(M[idx], D[idx])]] = True  # dòng 17
    n2, halo_labels = components(n_nodes, src, dst, ~(removed | halo))  # dòng 18
    return CutResult(
        labels, halo_labels, n1, n2, sel.L,
        np.flatnonzero(removed), np.flatnonzero(halo), sel, list(sel.notes),
    )
