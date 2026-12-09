"""Kiểm thử src/torque_cut.py (C04) bằng ví dụ trong bài báo (Bảng 1, Hình 2) và cài đặt tham chiếu độc lập."""

import numpy as np
import pytest

import torque_cut as TC
from torque import build_tree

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


# ---------- P7: tham số cut_policy ("paper" | "p7a" | "p7b"), xem docstring đầu src/torque_cut.py ----------
POLICIES = ("paper", "p7a", "p7b")

# Ví dụ tự dựng (KHÔNG phải của bài báo): Large_C = {C1, C2, C3}; hai kết nối cuối có τ cỡ 1e-4 và 1e-8
# nên TGap_7 = 1e4 lớn nhất ở đuôi, trong khi TGap_3 = 3600 là khoảng cách thật giữa phần đầu và phần thân.
M_TAIL = np.array([50, 40, 30, 1, 1, 1, 1, 1], dtype=float)
D_TAIL = np.array([100, 80, 60, 0.5, 0.4, 0.3, 1e-4, 1e-8])


def test_cut_policy_rejects_unknown_value():
    with pytest.raises(ValueError):
        TC.select_abnormal(M_TAIL, D_TAIL, cut_policy="p8")
    src, dst = list(range(8)), list(range(1, 9))
    with pytest.raises(ValueError):
        TC.torque_cut(9, src, dst, M_TAIL, D_TAIL, cut_policy="sai")


def test_cut_policy_default_is_paper():
    default = TC.select_abnormal(M_TAIL, D_TAIL)
    explicit = TC.select_abnormal(M_TAIL, D_TAIL, cut_policy="paper")
    assert default.cut_policy == explicit.cut_policy == "paper"
    assert default.L == explicit.L == 7  # Eq. (6) nguyên văn chọn đuôi


@pytest.mark.parametrize("policy", POLICIES)
def test_policies_agree_on_paper_example(policy):
    # Ví dụ Bảng 1: Large_C = {C5, C6} nằm đúng ở đầu TSCL nên P7 không đổi kết quả.
    sel = TC.select_abnormal(M_PAPER, D_PAPER, cut_policy=policy)
    assert sel.L == 2 and set(sel.abnormal_idx + 1) == {5, 6} and sel.cut_policy == policy


@pytest.mark.parametrize("policy", ("p7a", "p7b"))
def test_p7_avoids_tail_gap(policy):
    paper = TC.select_abnormal(M_TAIL, D_TAIL)
    sel = TC.select_abnormal(M_TAIL, D_TAIL, cut_policy=policy)
    assert list(np.flatnonzero(sel.large_mask)) == [0, 1, 2]
    assert sel.L == 3 and set(sel.abnormal_idx) == {0, 1, 2}
    assert np.allclose(sel.tgap, paper.tgap)  # tgap luôn là Eq. (6) gốc; chỉ argmax bị giới hạn
    assert not sel.notes


@pytest.mark.parametrize("policy", POLICIES)
def test_known_k_ignores_cut_policy(policy):
    sel = TC.select_abnormal(M_TAIL, D_TAIL, n_clusters=3, cut_policy=policy)
    assert sel.L == 2 and set(sel.abnormal_idx) == {0, 1}


@pytest.mark.parametrize("policy", ("p7a", "p7b"))
def test_p7_falls_back_to_paper_without_valid_position(policy):
    M, D = [10, 1], [1, 10]  # Large_C rỗng (như test_empty_large_policy)
    sel = TC.select_abnormal(M, D, cut_policy=policy)
    assert sel.L == TC.select_abnormal(M, D).L == 1
    assert any("P7" in note for note in sel.notes)
    sel0 = TC.select_abnormal([4, 3, 2], [1, 0, 0], cut_policy=policy)  # mọi TGap đều NaN: giữ L = 0 (P1)
    assert sel0.L == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_torque_cut_passes_policy_and_keeps_halo(policy):
    src, dst = list(range(8)), list(range(1, 9))  # đường đi 9 đỉnh, 8 cạnh
    res = TC.torque_cut(9, src, dst, M_TAIL, D_TAIL, cut_policy=policy)
    base = TC.torque_cut(9, src, dst, M_TAIL, D_TAIL)
    assert res.selection.cut_policy == policy
    assert res.n_clusters == res.L + 1 == (8 if policy == "paper" else 4)
    assert np.array_equal(res.halo_edges, base.halo_edges)  # P7 chỉ đổi L, không đổi Eq. (10)


# ---------- cài đặt tham chiếu của P7 (tập hợp thuần Python), so với select_abnormal ----------
def _reference_L_p7(M, D, policy):
    n = len(M)
    tau = [M[i] * D[i] for i in range(n)]
    order = sorted(range(n), key=lambda i: -tau[i])
    mt, mm, md = sum(tau) / n, sum(M) / n, sum(D) / n
    large = {j for j in range(n) if tau[j] >= mt and M[j] >= mm and D[j] >= md}
    if not large:
        return None
    last = max(k + 1 for k, j in enumerate(order) if j in large)  # vị trí (từ 1) của Large_C cuối
    best, best_L = None, None
    for i in range(1, n):
        if policy == "p7a" and order[i - 1] not in large:
            continue
        if policy == "p7b" and i > last:
            continue
        t_i, t_n = tau[order[i - 1]], tau[order[i]]
        if t_n == 0:
            continue
        g = len(large & set(order[:i])) / len(large) * t_i / t_n
        if best is None or g > best:
            best, best_L = g, i
    return best_L


def test_p7_matches_reference_on_random_inputs():
    rng = np.random.default_rng(1)
    checked = a_differs_b = a_differs_paper = 0
    for _ in range(600):
        n = int(rng.integers(6, 40))
        M = rng.integers(1, 30, n).astype(float)
        D = rng.random(n) * 10 + 0.01
        D[: rng.integers(0, n // 2)] *= 1e-4  # đuôi τ rất nhỏ, tái tạo lỗi đuôi
        la, lb = (TC.select_abnormal(M, D, cut_policy=p).L for p in ("p7a", "p7b"))
        ref_a, ref_b = _reference_L_p7(list(M), list(D), "p7a"), _reference_L_p7(list(M), list(D), "p7b")
        if ref_a is None or ref_b is None:
            continue
        assert (la, lb) == (ref_a, ref_b)
        checked += 1
        a_differs_b += la != lb
        a_differs_paper += la != TC.select_abnormal(M, D).L
    assert checked > 300
    assert a_differs_b > 0 and a_differs_paper > 0  # hai biến thể không trùng nhau và P7 có tác dụng


# ---------- hồi quy trên dữ liệu thật (cần sklearn, dùng sẵn trong test_torque.py) ----------
@pytest.mark.parametrize("seed", [11, 17, 18])
def test_moons_tail_failure_regression(seed):
    # make_moons(300, noise=0.05): Eq. (6) nguyên văn (candidate="all") chọn đuôi TSCL và vỡ gần hết thành điểm lẻ.
    # Assert đầu CHỈ ghi nhận hành vi của chính sách "paper"; nếu sửa lỗi này thì cập nhật cùng notation.md mục 5.
    datasets = pytest.importorskip("sklearn.datasets")
    X, _ = datasets.make_moons(300, noise=0.05, random_state=seed)
    t = build_tree(X)
    args = (t.n_nodes, t.src, t.dst, t.M, t.D)
    assert TC.torque_cut(*args).n_clusters > 0.9 * t.n_nodes
    for policy in ("p7a", "p7b"):
        assert TC.torque_cut(*args, cut_policy=policy).n_clusters == 2


def test_single_cluster_data_is_always_split():
    # Hạn chế của Eq. (6) (notation.md [mở 2]): L >= 1 nên không bao giờ ra 1 cụm; P7 chỉ giảm số mảnh.
    datasets = pytest.importorskip("sklearn.datasets")
    X, _ = datasets.make_blobs(200, centers=1, cluster_std=0.6, random_state=0)
    t = build_tree(X)
    args = (t.n_nodes, t.src, t.dst, t.M, t.D)
    paper = TC.torque_cut(*args)
    assert paper.n_clusters > 100
    for policy in ("p7a", "p7b"):
        res = TC.torque_cut(*args, cut_policy=policy)
        assert 2 <= res.n_clusters < paper.n_clusters / 2
