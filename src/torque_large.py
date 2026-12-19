"""Torque Clustering cho dữ liệu lớn: kNN + MST (Borůvka), không dựng ma trận n x n (task C05).

Cơ sở (docs/P03_quy_tac_gop.md, nhận xét 6c): cây gộp G của ``build_tree`` là cây khung
nhỏ nhất (MST) của đồ thị khoảng cách đầy đủ. Hơn nữa, với mọi phân hoạch thành cụm,
cặp mẫu gần nhất giữa một cụm Γ và phần còn lại là cạnh nhỏ nhất cắt ngang lát cắt
(Γ, V \\ Γ), và cạnh đó thuộc MST (tính chất lát cắt; khi có khoảng cách bằng nhau thì MST
luôn chứa một cạnh có cùng độ dài nhỏ nhất đó). Do đó khoảng cách tới láng giềng gần nhất
Γ^N của mọi cụm, ở mọi tầng, tìm được chỉ bằng các cạnh MST. Cách làm:

1. ``mst_knn``: dựng MST Euclid chính xác bằng Borůvka. Mỗi vòng, cạnh nhỏ nhất ra
   khỏi mỗi thành phần được tìm trong danh sách k láng giềng gần nhất (KD-tree). Nếu
   chưa đủ chứng cứ (mọi láng giềng trong danh sách đều cùng thành phần), hỏi lại với k
   tăng dần, rồi tới KD-tree trên phần bù của thành phần đó. Danh sách kNN tốn O(n k);
   các lượt hỏi lại chia khối, mỗi khối tối đa ``_QUERY_BLOCK`` phần tử.
2. ``build_tree_large``: lặp lại các tầng gộp (Eq. 1-4) nhưng chỉ xét n - 1 cạnh MST.
   Mỗi tầng tốn O(n log n) (một lần sắp xếp).

Khi mọi khoảng cách cặp đều khác nhau, kết quả trùng với ``torque.build_tree`` (cùng
cạnh, cùng M, D, tầng, cùng thứ tự). KHI CÓ KHOẢNG CÁCH BẰNG NHAU (dữ liệu lưới, số
nguyên, đã làm tròn), kết quả có thể khác: bản này chỉ thấy các láng giềng hòa nằm trên
MST, nên có thể chọn cụm khác, kéo theo thứ tự gộp, M, số cụm và nhãn khác. Cây vẫn là
cây khung có cùng tổng độ dài. Xem docs/C05_du_lieu_lon.md mục 2.

Quy tắc hòa khi chọn láng giềng giống ``build_tree`` ([mở 3b]): khoảng cách nhỏ nhất,
rồi cụm có chỉ số nhỏ nhất, rồi cặp (p, q) theo thứ tự từ điển (trong số các cạnh MST).

KẾT QUẢ KHÔNG PHỤ THUỘC MÁY. Hai khoảng cách bằng nhau về toán học thường lệch nhau cỡ 1e-16 khi
tính bằng số thực, và độ lệch đó khác nhau giữa các máy (Shuttle từng ra K = 7 trên Windows, K = 4 trên
macOS). Vì vậy mọi phép so sánh ở đây dùng khoảng cách làm tròn theo bước ``_tie_step`` (lớn hơn sai số
làm tròn nhiều lần); bằng nhau sau khi làm tròn thì coi là hòa và chọn theo chỉ số. MST cũng được chọn theo
thứ tự (khoảng cách đã làm tròn, chỉ số nhỏ, chỉ số lớn) nên là duy nhất. D và tau vẫn dùng khoảng cách
chưa làm tròn.

Khoảng cách cosine (``metric="cosine"``): chuẩn hóa mỗi dòng về độ dài 1, khi đó
d_cos(x, y) = 1 - cos(x, y) = ||x - y||^2 / 2. Đây là hàm tăng của khoảng cách Euclid nên
MST và láng giềng gần nhất không đổi; chỉ cần đổi độ dài cạnh trước khi tính D (Eq. 4).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from torque import TorqueResult, TorqueTree, _components, noise_labels
from torque_cut import torque_cut

_QUERY_BLOCK = 2_000_000  # số phần tử (điểm x láng giềng) tối đa của một lượt hỏi lại, để giới hạn RAM
_MAX_K = 1024  # quá số láng giềng này thì chuyển sang KD-tree trên phần bù của thành phần
_TIE_STEP = 2.0 ** -36   # khoảng 1,5e-11, nhân với cỡ của dữ liệu


def _tie_step(X: np.ndarray) -> float:
    """Bước làm tròn khoảng cách khi so sánh: ``_TIE_STEP`` nhân lũy thừa của 2 cỡ max|X|."""
    top = float(np.abs(X).max(initial=0.0))
    # Làm tròn log2 (không phải lấy trần) để max|X| = 1 hay 0,999... đều cho cùng một bước.
    return _TIE_STEP * 2.0 ** float(np.round(np.log2(top))) if top > 0 else _TIE_STEP


def _check_X(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError("X phải có dạng (n, d)")
    if X.shape[0] == 0:
        raise ValueError("dữ liệu rỗng")
    if not np.all(np.isfinite(X)):
        raise ValueError("dữ liệu có NaN hoặc vô cực")
    return X


def _unit_rows(X: np.ndarray) -> np.ndarray:
    """Chia mỗi dòng cho độ dài của nó; dòng toàn 0 thì cosine không xác định nên báo lỗi."""
    scale = np.abs(X).max(axis=1, initial=0.0, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("khoảng cách cosine không xác định cho dòng toàn số 0")
    # Tránh tràn số khi bình phương. Chia cho lũy thừa của 2 nên không thêm sai số làm tròn.
    X = np.ldexp(X, -np.frexp(scale)[1])
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _knn(tree: cKDTree, X: np.ndarray, k: int):
    """k láng giềng gần nhất (không tính chính nó) của mọi điểm: (dist, idx) dạng (n, k)."""
    n = X.shape[0]
    dist, idx = tree.query(X, k=k + 1, workers=-1)
    dist, idx = np.atleast_2d(dist), np.atleast_2d(idx)
    self_mask = idx == np.arange(n)[:, None]
    # Nhiều điểm trùng nhau: chính nó có thể bị đẩy khỏi danh sách; khi đó bỏ cột cuối.
    no_self = ~self_mask.any(axis=1)
    self_mask[no_self, -1] = True
    keep = ~self_mask
    return dist[keep].reshape(n, k), idx[keep].reshape(n, k)


def _smallest_tied_neighbor(tree, X, pts, level, comp, kd, ki, step):
    """Với mỗi điểm p trong ``pts``: chỉ số nhỏ nhất trong các điểm ngoài thành phần của p có khoảng
    cách (đã làm tròn) bằng ``level``. Trả về n nếu không thấy.
    """
    n = X.shape[0]
    near = ki[pts]
    tied = (np.rint(kd[pts] / step) == level[:, None]) & (comp[near] != comp[pts][:, None])
    best = np.where(tied, near, n).min(axis=1)
    # Danh sách kNN dừng ngay tại mức hòa thì có thể còn thiếu điểm: hỏi lại theo bán kính.
    rest = np.flatnonzero(np.rint(kd[pts, -1] / step) <= level)
    if rest.size:
        radius = (level[rest] + 1) * step
        sizes = tree.query_ball_point(X[pts[rest]], radius, workers=-1, return_length=True)
        blocks = np.cumsum(sizes) // _QUERY_BLOCK
        for block in np.split(np.arange(rest.size), np.flatnonzero(np.diff(blocks)) + 1):
            found = tree.query_ball_point(X[pts[rest[block]]], radius[block], workers=-1)
            owner = np.repeat(rest[block], [len(f) for f in found])
            q = np.concatenate([np.asarray(f, dtype=np.int64) for f in found])
            dist = np.sqrt(((X[pts[owner]] - X[q]) ** 2).sum(axis=1))
            ok = (comp[q] != comp[pts[owner]]) & (np.rint(dist / step) == level[owner])
            np.minimum.at(best, owner[ok], q[ok])
    return best


def mst_knn(X, k: int = 10):
    """MST Euclid chính xác của X bằng Borůvka tăng tốc bằng kNN.

    Trả về ``(u, v, w)``: n - 1 cạnh, ``w`` là độ dài Euclid (chưa bình phương).
    ``k`` chỉ ảnh hưởng tốc độ. Khi có khoảng cách bằng nhau, MST được chọn theo thứ tự
    (khoảng cách đã làm tròn, chỉ số nhỏ, chỉ số lớn) nên vẫn là duy nhất.
    """
    X = _check_X(X)
    if k < 1:
        raise ValueError("k phải >= 1")
    n = X.shape[0]
    if n == 1:
        e = np.zeros(0, dtype=np.int64)
        return e, e.copy(), np.zeros(0)
    k = int(min(k, n - 1))
    step_d = _tie_step(X)
    tree = cKDTree(X)
    kd, ki = _knn(tree, X, k)
    rows = np.arange(n)

    U, V, W = [], [], []
    comp = np.arange(n)
    n_comp = n
    while n_comp > 1:
        # 1) Ứng viên từ danh sách kNN: láng giềng đầu tiên nằm ngoài thành phần.
        outside = comp[ki] != comp[:, None]
        has = outside.any(axis=1)
        first = outside.argmax(axis=1)
        cd = np.where(has, kd[rows, first], np.inf)
        cq = np.where(has, ki[rows, first], -1)

        # 2) Cận dưới cho điểm chưa có ứng viên: mọi điểm ngoài thành phần cách nó >= d_k.
        bound = np.full(n_comp, np.inf)
        np.minimum.at(bound, comp[~has], kd[~has, -1])

        best_d = np.full(n_comp, np.inf)
        np.minimum.at(best_d, comp[has], cd[has])

        # 3) Thành phần thiếu chứng cứ: tìm chính xác cho các điểm chưa có ứng viên.
        failing = np.flatnonzero(best_d + step_d >= bound)   # kể cả khi có thể hòa
        if failing.size:
            by_comp = np.argsort(comp, kind="stable")
            starts = np.searchsorted(comp[by_comp], np.arange(n_comp + 1))
        for c in failing:
            members = by_comp[starts[c]:starts[c + 1]]
            pts = members[~has[members]]
            lower = kd[pts, -1]          # cận dưới khoảng cách ra ngoài của từng điểm
            best = best_d[c]
            kk = k
            while pts.size:
                # Điểm có cận dưới > best không thể cho cạnh tốt hơn hoặc hòa: bỏ qua.
                alive = lower <= best + step_d
                pts, lower = pts[alive], lower[alive]
                if not pts.size:
                    break
                kk = min(4 * kk, members.size + 1, n)
                if kk > _MAX_K:
                    # Thành phần lớn, điểm nằm sâu bên trong: KD-tree trên phần bù.
                    others = np.flatnonzero(comp != c)
                    dd, jj = cKDTree(X[others]).query(X[pts], k=1, workers=-1)
                    cd[pts], cq[pts] = dd, others[jj]
                    break
                step = max(1, _QUERY_BLOCK // kk)
                rest_pts, rest_lower = [], []
                for s in range(0, pts.size, step):
                    block = pts[s:s + step]
                    block = block[lower[s:s + step] <= best + step_d]   # best có thể đã giảm ở khối trước
                    if not block.size:
                        continue
                    dd, jj = tree.query(X[block], k=kk)
                    out = comp[jj] != c
                    found = out.any(axis=1)
                    f = out.argmax(axis=1)[found]
                    fp = block[found]
                    cd[fp], cq[fp] = dd[found, f], jj[found, f]
                    if fp.size:
                        best = min(best, cd[fp].min())
                    rest_pts.append(block[~found]); rest_lower.append(dd[~found, -1])
                # kk = size + 1 thì chắc chắn đã tìm thấy, nên vòng lặp luôn dừng.
                if not rest_pts:
                    break
                pts, lower = np.concatenate(rest_pts), np.concatenate(rest_lower)

        # 4) Cạnh nhỏ nhất của mỗi thành phần theo khoảng cách đã làm tròn; hòa: cặp (min, max)
        #    nhỏ nhất theo thứ tự từ điển.
        level = np.full(n, np.inf)
        valid = cq >= 0
        level[valid] = np.rint(cd[valid] / step_d)
        best_level = np.full(n_comp, np.inf)
        np.minimum.at(best_level, comp[valid], level[valid])
        p = np.flatnonzero(valid & (level == best_level[comp]))
        q = np.minimum(_smallest_tied_neighbor(tree, X, p, level[p], comp, kd, ki, step_d), cq[p])
        d, lev, c = np.sqrt(((X[p] - X[q]) ** 2).sum(axis=1)), level[p], comp[p]
        lo, hi = np.minimum(p, q), np.maximum(p, q)
        order = np.lexsort((hi, lo, c))
        _, first_of = np.unique(c[order], return_index=True)
        pick = order[first_of]

        # 5) Thêm cạnh, bỏ cạnh trùng hoặc tạo chu trình (union-find).
        parent = np.arange(n_comp)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for t in pick[np.lexsort((hi[pick], lo[pick], lev[pick]))]:
            a, b = find(comp[p[t]]), find(comp[q[t]])
            if a != b:
                parent[a] = b
                U.append(int(p[t])); V.append(int(q[t])); W.append(float(d[t]))

        g = coo_matrix((np.ones(len(U)), (U, V)), shape=(n, n))
        n_comp, comp = connected_components(g, directed=False)

    return np.asarray(U, dtype=np.int64), np.asarray(V, dtype=np.int64), np.asarray(W, dtype=float)


def build_tree_large(
    X, *, k: int = 10, mass_rule: bool = True, metric: str = "euclidean"
) -> TorqueTree:
    """Như ``torque.build_tree`` nhưng chỉ xét cạnh MST (không có ma trận n x n).

    Tham số
    -------
    X : array (n, d)
        Dữ liệu.
    k : int
        Số láng giềng dùng để tăng tốc Borůvka (không đổi kết quả).
    mass_rule : bool
        Như ``build_tree``: False bỏ điều kiện khối lượng Eq. (1) (ablation T05).
    metric : "euclidean" | "cosine"
        "cosine" tương đương ``build_tree(dist=cdist(X, X, "cosine"))``; báo lỗi nếu X có
        dòng toàn số 0.
    """
    if metric not in ("euclidean", "cosine"):
        raise ValueError('metric phải là "euclidean" hoặc "cosine"')
    X = _check_X(X)
    n = X.shape[0]
    if metric == "cosine":
        X = _unit_rows(X)
    tu, tv, tw = mst_knn(X, k=k)
    level = np.rint(tw / _tie_step(X))      # dùng để so sánh; khoảng cách thật chỉ dùng cho D
    if metric == "cosine":
        tw = tw ** 2 / 2                    # độ dài Euclid giữa hai vector đơn vị -> d_cos
    # Mỗi cạnh MST xét theo cả hai chiều: (cụm của p) -> (cụm của q).
    P = np.concatenate([tu, tv])
    Q = np.concatenate([tv, tu])
    Wd = np.concatenate([tw, tw])
    level = np.concatenate([level, level])

    src, dst, M, D, layer, ms, md = [], [], [], [], [], [], []
    n_clusters, labels = n, np.arange(n)
    history = []
    ell = 0
    while n_clusters > 1:
        history.append(n_clusters)
        mass = np.bincount(labels, minlength=n_clusters)
        li, lj = labels[P], labels[Q]
        cross = li != lj
        ci, cj, p, q, w, lev = li[cross], lj[cross], P[cross], Q[cross], Wd[cross], level[cross]
        # Láng giềng gần nhất của mỗi cụm: d nhỏ nhất, rồi cụm j nhỏ nhất, rồi (p, q) nhỏ nhất.
        order = np.lexsort((q, p, cj, lev, ci))
        _, first = np.unique(ci[order], return_index=True)
        sel = order[first]                      # một dòng cho mỗi cụm i, theo i tăng dần
        i, j = ci[sel], cj[sel]
        keep = (mass[i] <= mass[j]) if mass_rule else np.ones(i.size, bool)   # Eq. (1)
        sel, i, j = sel[keep], i[keep], j[keep]
        key = np.minimum(i, j) * n_clusters + np.maximum(i, j)
        _, uniq = np.unique(key, return_index=True)                         # [mở 3a]
        uniq.sort()                             # giữ thứ tự i tăng dần như build_tree
        if uniq.size == 0:
            raise RuntimeError("tầng không sinh kết nối nào")
        sel, i, j = sel[uniq], i[uniq], j[uniq]
        src.extend(p[sel].tolist()); dst.extend(q[sel].tolist())
        M.extend((mass[i].astype(float) * mass[j]).tolist())                # Eq. (3)
        D.extend((w[sel] ** 2).tolist())                                     # Eq. (4)
        layer.extend([ell] * sel.size)
        ms.extend(mass[i].tolist()); md.extend(mass[j].tolist())
        n_clusters, labels = _components(n, src, dst)
        ell += 1

    as_int = lambda a: np.asarray(a, dtype=np.int64)  # noqa: E731
    return TorqueTree(
        n_nodes=n, src=as_int(src), dst=as_int(dst),
        M=np.asarray(M, dtype=float), D=np.asarray(D, dtype=float),
        layer=as_int(layer), mass_src=as_int(ms), mass_dst=as_int(md),
        n_layers=ell, n_clusters_per_layer=history,
    )


def torque_clustering_large(
    X,
    *,
    k: int = 10,
    n_clusters: int | None = None,
    candidate: str = "all",
    empty_large_policy: str = "ratio_only",
    mass_rule: bool = True,
    cut_policy: str = "paper",
    metric: str = "euclidean",
) -> TorqueResult:
    """Như ``torque.torque_clustering`` nhưng dùng ``build_tree_large`` (dữ liệu lớn).

    ``k`` và ``metric`` ("euclidean" | "cosine") truyền xuống ``build_tree_large``.
    Các tham số còn lại có cùng ý nghĩa với ``torque_clustering`` và ``torque_cut``.
    """
    tree = build_tree_large(X, k=k, mass_rule=mass_rule, metric=metric)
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
