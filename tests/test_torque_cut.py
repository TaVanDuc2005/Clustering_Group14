"""Kiểm thử src/torque_cut.py (C04) bằng ví dụ trong bài báo (Bảng 1, Hình 2) và cài đặt tham chiếu độc lập."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torque_cut as TC  # noqa: E402

# Bảng 1A/1B của bài báo: kết nối C1..C6 (giá trị trong bài đã làm tròn)
M_PAPER = np.array([30, 30, 20, 20, 289, 272], dtype=float)
D_PAPER = np.array([0.64, 1.00, 0.64, 1.44, 15.83, 14.50])
# Đỉnh = 7 cụm lớp hai (đại diện): 0=đỏ(15) 1=xanh dương(2) 2=xanh lá(10) 3=hồng(3) 4=tím(2) 5=lam nhạt(2) 6=cụm 16
EDGES_PAPER = [(1, 0), (3, 2), (4, 2), (5, 2), (2, 0), (6, 0)]  # C1..C6


def test_paper_example_tscl_and_tgap():
    sel = TC.select_abnormal(M_PAPER, D_PAPER)
    assert list(sel.order + 1) == [5, 6, 2, 4, 1, 3]  # TSCL trong Hình 2I: C5, C6, C2, C4, C1, C3
    assert list(np.flatnonzero(sel.large_mask) + 1) == [5, 6]  # Large_C = {C5, C6}
    expected = [0.58, 131.467, 1.042, 1.5, 1.5]
    assert np.allclose(sel.tgap, expected, atol=1e-3)
    assert sel.L == 2 and set(sel.abnormal_idx + 1) == {5, 6}  # TGap_L nằm giữa C6 và C2


def test_paper_example_graph_gives_three_clusters_and_no_halo():
    src, dst = zip(*EDGES_PAPER)
    res = TC.torque_cut(7, src, dst, M_PAPER, D_PAPER)
    assert res.n_clusters == res.L + 1 == 3
    lab = res.labels
    assert lab[0] == lab[1] and len({lab[2], lab[3], lab[4], lab[5]}) == 1
    assert len({lab[0], lab[2], lab[6]}) == 3
    assert res.halo_edges.size == 0 and res.n_halo_components == 3  # Halo_C rỗng trong ví dụ


def test_known_k_matches_paper_rule():
    sel = TC.select_abnormal(M_PAPER, D_PAPER, n_clusters=3)  # K-1 = 2 kết nối τ lớn nhất
    assert set(sel.abnormal_idx + 1) == {5, 6}


def test_halo_synthetic():
    # Ví dụ tự dựng (KHÔNG phải của bài báo): chỉ kết nối thứ 5 có M nhỏ, D lớn, D/M lớn.
    M = np.array([100, 100, 100, 100, 2, 2, 2], dtype=float)
    D = np.array([1, 1, 1, 1, 9, 1, 1], dtype=float)
    assert list(np.flatnonzero(TC.halo_mask(M, D))) == [4]


def test_zero_torque_policy():
    sel = TC.select_abnormal([4, 3, 2], [1, 0, 0])  # τ = [4, 0, 0]: mọi mẫu số τ̇_{i+1} đều bằng 0
    assert np.isnan(sel.tgap).all() and sel.L == 0


def test_empty_large_policy():
    M, D = [10, 1], [1, 10]  # τ = [10, 10]; không kết nối nào thỏa đồng thời cả ba điều kiện
    assert not TC.large_connections(M, D).any()
    sel = TC.select_abnormal(M, D)
    assert np.allclose(sel.omega, 1) and sel.L == 1 and sel.notes
    try:
        TC.select_abnormal(M, D, empty_large_policy="raise")
    except ValueError:
        return
    raise AssertionError("cần ném ValueError")


def test_non_candidate_edges_never_removed_and_excluded_from_stats():
    # đường đi 0-1-2-3; cạnh e0 (lớp mẫu đơn) không tham gia quyết định
    src, dst = [0, 1, 2], [1, 2, 3]
    M, D = [1, 50, 40], [1, 100, 1]
    res = TC.torque_cut(4, src, dst, M, D, candidate=[False, True, True])
    assert 0 not in res.abnormal_edges and list(res.abnormal_edges) == [1]
    assert res.labels[0] == res.labels[1] != res.labels[2] == res.labels[3]


# ---------- cài đặt tham chiếu: đúng nguyên văn Eq. (6)-(9), dùng tập hợp thuần Python ----------
def _reference_L(M, D):
    n = len(M)
    tau = [M[i] * D[i] for i in range(n)]
    order = sorted(range(n), key=lambda i: -tau[i])  # sort ổn định
    mt, mm, md = sum(tau) / n, sum(M) / n, sum(D) / n
    large = {j for j in range(n) if tau[j] >= mt and M[j] >= mm and D[j] >= md}
    if not large:
        return None
    best, bestL = None, None
    for i in range(1, n):
        top = set(order[:i])
        omega = len(large & top) / len(large)
        t_i, t_n = tau[order[i - 1]], tau[order[i]]
        if t_n == 0:
            continue
        g = omega * t_i / t_n
        if best is None or g > best:
            best, bestL = g, i
    return bestL


def test_matches_reference_on_random_inputs():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(300):
        n = int(rng.integers(3, 40))
        M = rng.integers(1, 30, n).astype(float)
        D = rng.random(n) * 10 + 0.01
        ref = _reference_L(list(M), list(D))
        if ref is None:
            continue
        assert TC.select_abnormal(M, D).L == ref
        checked += 1
    assert checked > 150


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)
