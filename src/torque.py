"""Lõi Torque Clustering: dựng cây gộp theo khối lượng (task C03).

Cài đặt Eq. (1)-(4) và dòng 3-11 của Algorithm 1 trong Yang & Lin, IEEE TPAMI 2025,
theo ghi chú ``docs/P03_quy_tac_gop.md`` và bảng ký hiệu ``docs/notation.md``.
Bước cắt cạnh (Eq. 5-10, dòng 12-18) nằm ở ``torque_cut.py`` (C04).

Bản này dùng ma trận khoảng cách đầy đủ n x n (bộ nhớ O(n^2)), phù hợp tới vài nghìn
mẫu. Bản cho dữ liệu lớn (kNN + MST, task C05) nằm ở ``torque_large.py``, cho cùng
``TorqueTree`` mà không cần ma trận n x n (lưu ý khi có khoảng cách bằng nhau, xem file đó).

Lựa chọn của nhóm (bài báo không quy định, xem docs/notation.md mục 3):
* Khoảng cách Euclid khi truyền ``X``; khoảng cách khác (vd. cosine) truyền qua ``dist``. Khoảng cách giữa hai cụm là min giữa hai thành viên (Eq. 4 / §2.2).
* Gộp đến khi còn 1 cụm ([mở 2]) nên G là cây khung n - 1 cạnh.
* Hai cụm cùng khối lượng là láng giềng gần nhất của nhau chỉ sinh MỘT kết nối ([mở 3a]).
* Nhiều cụm cách đều: chọn cụm có chỉ số nhỏ nhất ([mở 3b]). Chỉ số cụm ở mỗi tầng do
  ``connected_components`` gán, tức theo thứ tự mẫu có chỉ số nhỏ nhất của cụm.
  Trong cụm láng giềng đó, cặp mẫu (p, q) được chọn theo thứ tự từ điển nhỏ nhất.
* Điểm halo: trong mỗi cụm cuối, thành phần lớn nhất là lõi, phần còn lại là nhiễu ([mở 4]).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from torque_cut import CutResult, torque_cut

NOISE_LABEL = -1


@dataclass
class TorqueTree:
    """Đồ thị G sau khi gộp xong; mỗi phần tử mảng là một kết nối C_i."""

    n_nodes: int
    src: np.ndarray        # mẫu đầu nguồn (thuộc cụm Γ_i nhẹ hơn hoặc bằng)
    dst: np.ndarray        # mẫu đầu đích (thuộc cụm láng giềng gần nhất Γ_i^N)
    M: np.ndarray          # Eq. (3): θ_i · θ_i^N, khối lượng tại tầng sinh kết nối
    D: np.ndarray          # Eq. (4): d(Γ_i, Γ_i^N)^2
    layer: np.ndarray      # tầng sinh kết nối, 0 = tầng mẫu đơn
    mass_src: np.ndarray   # θ_i
    mass_dst: np.ndarray   # θ_i^N
    n_layers: int          # số tầng đã chạy (số lần áp dụng Eq. 1)
    n_clusters_per_layer: list = field(default_factory=list)  # số cụm ở đầu mỗi tầng

    @property
    def tau(self) -> np.ndarray:
        """Eq. (5): torque của từng kết nối."""
        return self.M * self.D


def _distance_matrix(X, dist) -> np.ndarray:
    if (X is None) == (dist is None):
        raise ValueError("truyền đúng một trong hai: X hoặc dist")
    if dist is not None:
        S = np.asarray(dist, dtype=float)
        if S.ndim != 2 or S.shape[0] != S.shape[1]:
            raise ValueError("dist phải là ma trận vuông n x n")
        if not np.all(np.isfinite(S)):
            raise ValueError("dist có NaN hoặc vô cực")
        if not np.allclose(S, S.T):
            raise ValueError("dist phải đối xứng")
        if np.any(S < 0):
            raise ValueError("dist không được có giá trị âm")
        if not np.allclose(np.diag(S), 0.0):
            raise ValueError("đường chéo của dist phải bằng 0")
    else:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if X.ndim != 2:
            raise ValueError("X phải có dạng (n, d)")
        S = cdist(X, X)
    if not np.all(np.isfinite(S)):
        raise ValueError("dữ liệu có NaN hoặc vô cực")
    if S.shape[0] == 0:
        raise ValueError("dữ liệu rỗng")
    return S


def _components(n: int, src: list, dst: list) -> tuple[int, np.ndarray]:
    """Eq. (2): cụm mới = thành phần liên thông của G."""
    g = coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    k, labels = connected_components(g, directed=False)
    return int(k), labels


def _nearest_cluster(S: np.ndarray, labels: np.ndarray, members: np.ndarray, i: int):
    """Láng giềng gần nhất của cụm i: trả về (j, p, q, d) với p ∈ Γ_i, q ∈ Γ_j, d = S[p, q]."""
    block = S[members]                      # |Γ_i| x n, bản sao
    block[:, members] = np.inf              # bỏ khoảng cách nội cụm
    d = block.min()
    rows, cols = np.nonzero(block == d)     # mọi cặp đạt min (thường chỉ một)
    j = labels[cols].min()                  # [mở 3b]: cụm láng giềng có chỉ số nhỏ nhất
    keep = labels[cols] == j
    pairs = sorted(zip(members[rows[keep]].tolist(), cols[keep].tolist()))
    p, q = pairs[0]
    return int(j), p, q, float(d)


def build_tree(X=None, *, dist=None, mass_rule: bool = True) -> TorqueTree:
    """Dựng cây gộp của Torque Clustering (Algorithm 1, dòng 3-11).

    Tham số
    -------
    X : array (n, d), tùy chọn
        Dữ liệu; khoảng cách Euclid được tính bằng ``cdist``.
    dist : array (n, n), tùy chọn
        Ma trận khoảng cách cho sẵn (Algorithm 1 cho phép đầu vào là ma trận khoảng cách).
        Phải đối xứng, không âm, đường chéo bằng 0.
    mass_rule : bool, mặc định True
        True: chỉ nối khi θ_i <= θ_i^N (Eq. 1). False: mọi cụm đều nối tới láng giềng gần
        nhất, bỏ điều kiện khối lượng; dùng cho ablation T05 ("bỏ điều kiện mass").
        Cây khi đó vẫn là MST nhưng thứ tự gộp, và do đó M, khác đi.

    Trả về
    ------
    TorqueTree với n - 1 kết nối (G là cây khung).
    """
    S = _distance_matrix(X, dist)
    n = S.shape[0]
    src, dst, M, D, layer, ms, md = [], [], [], [], [], [], []
    n_clusters, labels = n, np.arange(n)     # tầng 0: mỗi mẫu là một cụm
    history = []
    ell = 0
    while n_clusters > 1:
        history.append(n_clusters)
        mass = np.bincount(labels, minlength=n_clusters)   # Eq. (P3.1)
        order = np.argsort(labels, kind="stable")
        groups = np.split(order, np.cumsum(mass)[:-1])     # groups[i] = chỉ số mẫu của Γ_i
        seen = set()
        added = 0
        for i in range(n_clusters):
            j, p, q, d = _nearest_cluster(S, labels, groups[i], i)
            if mass_rule and mass[i] > mass[j]:
                continue                                    # Eq. (1): láng giềng nhẹ hơn, không nối
            pair = (min(i, j), max(i, j))
            if pair in seen:
                continue                                    # [mở 3a]: cặp đã nối từ phía bên kia
            seen.add(pair)
            src.append(p); dst.append(q)
            M.append(float(mass[i]) * float(mass[j]))       # Eq. (3)
            D.append(d * d)                                 # Eq. (4)
            layer.append(ell); ms.append(int(mass[i])); md.append(int(mass[j]))
            added += 1
        if added == 0:  # không thể xảy ra (cụm nhẹ nhất luôn nối được); giữ để tránh lặp vô hạn
            raise RuntimeError("tầng không sinh kết nối nào")
        n_clusters, labels = _components(n, src, dst)
        ell += 1

    as_int = lambda a: np.asarray(a, dtype=np.int64)  # noqa: E731
    return TorqueTree(
        n_nodes=n, src=as_int(src), dst=as_int(dst),
        M=np.asarray(M, dtype=float), D=np.asarray(D, dtype=float),
        layer=as_int(layer), mass_src=as_int(ms), mass_dst=as_int(md),
        n_layers=ell, n_clusters_per_layer=history,
    )


def noise_labels(labels: np.ndarray, halo_labels: np.ndarray) -> np.ndarray:
    """[mở 4]: trong mỗi cụm cuối, giữ thành phần halo lớn nhất làm lõi, phần còn lại gán -1.

    Hòa kích thước thì giữ thành phần có nhãn nhỏ nhất.
    """
    labels = np.asarray(labels)
    halo_labels = np.asarray(halo_labels)
    out = labels.copy()
    if labels.size == 0:
        return out
    sizes = np.bincount(halo_labels)
    # Vector hóa (O(n log n), không lặp theo từng cụm): mỗi cặp (cụm k, thành phần h) xuất hiện,
    # sắp theo k, rồi kích thước h giảm dần, rồi h tăng dần; phần tử đầu của mỗi k là lõi.
    k_u, h_u = np.unique(np.stack([labels, halo_labels]), axis=1)
    order = np.lexsort((h_u, -sizes[h_u], k_u))
    k_s = k_u[order]
    first = np.r_[True, k_s[1:] != k_s[:-1]]
    cluster_ids, cores = k_s[first], h_u[order][first]          # cluster_ids tăng dần
    core_of_point = cores[np.searchsorted(cluster_ids, labels)]
    out[halo_labels != core_of_point] = NOISE_LABEL
    return out


@dataclass
class TorqueResult:
    labels: np.ndarray        # φ: L + 1 cụm, mọi điểm đều có nhãn (dùng cho bảng kết quả chính)
    labels_noise: np.ndarray  # như labels nhưng điểm halo mang nhãn -1
    n_clusters: int
    tree: TorqueTree
    cut: CutResult


def torque_clustering(
    X=None,
    *,
    dist=None,
    n_clusters: int | None = None,
    candidate: str = "all",
    empty_large_policy: str = "ratio_only",
    mass_rule: bool = True,
    cut_policy: str = "paper",
) -> TorqueResult:
    """Chạy trọn Torque Clustering: dựng cây (C03) rồi cắt cạnh và tìm nhiễu (C04).

    Tham số
    -------
    n_clusters : int, tùy chọn
        Nếu biết trước K thì cắt K - 1 kết nối có τ lớn nhất thay vì dùng TGap (§3.3.2).
    candidate : "all" | "layer>=1"
        Kết nối nào tham gia thống kê ([mở 1]). "all" theo Algorithm 1 (mặc định);
        "layer>=1" bỏ các kết nối ở tầng mẫu đơn, giống cách Bảng 1 của bài báo trình bày.
    mass_rule : bool
        Truyền xuống ``build_tree``; False để chạy biến thể ablation bỏ Eq. (1).
    cut_policy : "paper" | "p7a" | "p7b"
        Truyền xuống ``torque_cut``. "paper" (mặc định) là Eq. (6) nguyên văn; "p7a"/"p7b"
        là chính sách P7 của nhóm (ablation T05), xem docstring đầu ``src/torque_cut.py``.
        Không có tác dụng khi đã truyền ``n_clusters``.
    """
    tree = build_tree(X, dist=dist, mass_rule=mass_rule)
    if candidate == "all":
        cand = None
    elif candidate == "layer>=1":
        cand = tree.layer >= 1
    else:
        raise ValueError('candidate phải là "all" hoặc "layer>=1"')
    cut = torque_cut(
        tree.n_nodes, tree.src, tree.dst, tree.M, tree.D,
        candidate=cand, empty_large_policy=empty_large_policy, n_clusters=n_clusters,
        cut_policy=cut_policy,
    )
    return TorqueResult(
        labels=cut.labels,
        labels_noise=noise_labels(cut.labels, cut.halo_labels),
        n_clusters=cut.n_clusters,
        tree=tree,
        cut=cut,
    )
