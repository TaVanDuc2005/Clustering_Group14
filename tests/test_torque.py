"""Kiểm thử src/torque.py (C03): ví dụ tính tay trong docs/P03_quy_tac_gop.md và các tính chất ở mục 6."""

import numpy as np
import pytest
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

from torque import NOISE_LABEL, build_tree, noise_labels, torque_clustering

X_HAND = np.array([0, 1, 3, 4, 8, 9, 10, 20, 21], dtype=float)


def _blobs(seed, n_per=60, centers=((0, 0), (8, 0), (0, 8)), std=0.6):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, std, (n_per, 2)) for c in centers])
    y = np.repeat(np.arange(len(centers)), n_per)
    return X, y


def test_hand_example_connections():
    t = build_tree(X_HAND)
    got = sorted(zip(t.layer.tolist(), t.M.tolist(), t.D.tolist()))
    expected = sorted([(0, 1.0, 1.0)] * 5 + [(1, 4.0, 4.0), (1, 6.0, 100.0), (2, 20.0, 16.0)])
    assert got == expected
    assert t.n_layers == 3
    assert t.n_clusters_per_layer == [9, 4, 2]


def test_hand_example_mass_rule():
    t = build_tree(X_HAND)
    # Tầng 1: C = {8, 9, 10} (θ = 3) có láng giềng B = {3, 4} (θ = 2) nhẹ hơn nên không nối.
    # Cạnh 4–8 chỉ xuất hiện ở tầng 2 với M = 4·5 = 20.
    edges = {frozenset((int(a), int(b))): (int(l), m) for a, b, l, m in zip(t.src, t.dst, t.layer, t.M)}
    assert edges[frozenset((3, 4))] == (2, 20.0)          # mẫu 4 và 8 (chỉ số 3 và 4)
    assert edges[frozenset((6, 7))] == (1, 6.0)           # E → C: mẫu 10 và 20
    assert all(ms <= md for ms, md in zip(t.mass_src, t.mass_dst))  # Eq. (1)


def test_hand_example_largest_torques():
    t = build_tree(X_HAND)
    assert sorted(t.tau)[-2:] == [320.0, 600.0]


@pytest.mark.parametrize("seed", range(5))
def test_tree_is_spanning_tree(seed):
    X, _ = _blobs(seed)
    t = build_tree(X)
    n = len(X)
    assert t.src.size == n - 1
    pairs = {frozenset(e) for e in zip(t.src.tolist(), t.dst.tolist())}
    assert len(pairs) == n - 1                            # không có cạnh trùng
    from torque import _components
    k, _ = _components(n, t.src.tolist(), t.dst.tolist())
    assert k == 1                                         # liên thông + n - 1 cạnh => cây


@pytest.mark.parametrize("seed", range(5))
def test_tree_is_minimum_spanning_tree(seed):
    # P03 mục 6c: mọi kết nối là cạnh MST, nên tổng độ dài bằng trọng số MST.
    X, _ = _blobs(seed)
    mst = minimum_spanning_tree(cdist(X, X))
    assert np.isclose(np.sqrt(build_tree(X).D).sum(), mst.sum())


def test_distance_matrix_input_matches_features():
    X, _ = _blobs(0)
    a, b = build_tree(X), build_tree(dist=cdist(X, X))
    for f in ("src", "dst", "M", "D", "layer"):
        assert np.allclose(getattr(a, f), getattr(b, f))


def test_uniform_scaling_invariance():
    # P03 mục 6d.
    X, _ = _blobs(1)
    a, b = torque_clustering(X), torque_clustering(7.5 * X)
    assert np.array_equal(a.labels, b.labels)
    assert np.array_equal(a.labels_noise, b.labels_noise)


@pytest.mark.parametrize("seed", range(3))
def test_separated_blobs_recovered(seed):
    from sklearn.metrics import adjusted_rand_score
    X, y = _blobs(seed)
    r = torque_clustering(X)
    assert r.n_clusters == 3
    assert adjusted_rand_score(y, r.labels) == 1.0


def test_known_k():
    X, y = _blobs(0)
    r = torque_clustering(X, n_clusters=2)
    assert r.n_clusters == 2


def test_candidate_layer_ge_1():
    X, _ = _blobs(0)
    r = torque_clustering(X, candidate="layer>=1")
    assert r.n_clusters == 3
    with pytest.raises(ValueError):
        torque_clustering(X, candidate="sai")


def test_outlier_marked_as_noise():
    X, _ = _blobs(0)
    Xo = np.vstack([X, [[4.0, 30.0]]])
    r = torque_clustering(Xo)
    assert r.labels_noise[-1] == NOISE_LABEL
    assert (r.labels_noise[:-1] != NOISE_LABEL).mean() > 0.9


def test_noise_labels_rule():
    labels = np.array([0, 0, 0, 0, 1, 1, 1])
    halo = np.array([0, 0, 0, 1, 2, 2, 3])
    assert noise_labels(labels, halo).tolist() == [0, 0, 0, -1, 1, 1, -1]


def test_ties_are_deterministic():
    # Lưới đều: rất nhiều khoảng cách bằng nhau; kết quả phải giống nhau qua các lần chạy và vẫn là cây.
    g = np.array([(i, j) for i in range(5) for j in range(5)], dtype=float)
    a, b = build_tree(g), build_tree(g)
    assert np.array_equal(a.src, b.src) and np.array_equal(a.dst, b.dst)
    assert a.src.size == len(g) - 1


def test_small_inputs():
    assert torque_clustering(np.array([[0.0, 0.0]])).labels.tolist() == [0]
    assert build_tree(np.array([[0.0], [1.0]])).M.tolist() == [1.0]
    with pytest.raises(ValueError):
        build_tree(np.zeros((0, 2)))
    with pytest.raises(ValueError):
        build_tree(np.array([[0.0], [np.nan]]))
    with pytest.raises(ValueError):
        build_tree(X_HAND, dist=cdist(X_HAND[:, None], X_HAND[:, None]))


# ---------- bổ sung theo review PR #5 ----------

def test_hand_example_final_clusters():
    # Tích hợp build_tree + torque_cut trên ví dụ P03: ba nhóm nhìn thấy bằng mắt.
    r = torque_clustering(X_HAND)
    assert r.cut.L == 2
    assert r.labels.tolist() == [0, 0, 0, 0, 1, 1, 1, 2, 2]
    assert r.labels_noise.tolist() == r.labels.tolist()


def test_duplicate_points():
    # Điểm trùng nhau cho D = 0. Không kiểm bằng minimum_spanning_tree vì scipy coi 0 là "không có cạnh".
    X = np.array([[0, 0], [0, 0], [0, 0], [1, 0], [5, 5], [5, 5], [6, 5]], dtype=float)
    t = build_tree(X)
    assert t.src.size == len(X) - 1
    assert (t.D == 0).sum() == 3
    from torque import _components
    assert _components(len(X), t.src.tolist(), t.dst.tolist())[0] == 1
    r = torque_clustering(X)
    assert r.labels.tolist() == [0, 0, 0, 0, 1, 1, 1]


def test_all_points_identical():
    r = torque_clustering(np.zeros((5, 2)))
    assert r.tree.src.size == 4 and np.all(r.tree.D == 0)
    assert r.n_clusters == 1  # τ toàn 0: không có TGap hợp lệ, L = 0 (chính sách P1)


@pytest.mark.xfail(strict=True, reason="lỗi đuôi TSCL với candidate='all' và cut_policy='paper' (docs/notation.md "
                                       "mục 5); P7 sửa được nhưng không bật mặc định, xem test_moons_cut_policy_p7")
@pytest.mark.parametrize("seed", [11, 17, 18])
def test_moons_tail_regression(seed):
    from sklearn.datasets import make_moons
    X, _ = make_moons(300, noise=0.05, random_state=seed)
    assert torque_clustering(X).n_clusters == 2


@pytest.mark.parametrize("seed", [11, 17, 18])
def test_moons_layer_ge_1_ok(seed):
    from sklearn.datasets import make_moons
    X, _ = make_moons(300, noise=0.05, random_state=seed)
    assert torque_clustering(X, candidate="layer>=1").n_clusters == 2


@pytest.mark.parametrize("policy", ["p7a", "p7b"])
@pytest.mark.parametrize("seed", [11, 17, 18])
def test_moons_cut_policy_p7(seed, policy):
    # cut_policy được truyền xuống torque_cut (C04, chính sách P7): tránh lỗi đuôi ở cùng các seed trên.
    from sklearn.datasets import make_moons
    X, _ = make_moons(300, noise=0.05, random_state=seed)
    r = torque_clustering(X, cut_policy=policy)
    assert r.n_clusters == 2 and r.cut.selection.cut_policy == policy


def test_cut_policy_default_and_known_k():
    X, _ = _blobs(0)
    default = torque_clustering(X)
    assert default.cut.selection.cut_policy == "paper"
    assert np.array_equal(default.labels, torque_clustering(X, cut_policy="paper").labels)
    for policy in ("paper", "p7a", "p7b"):  # biết trước K thì cut_policy không có tác dụng
        assert torque_clustering(X, n_clusters=3, cut_policy=policy).n_clusters == 3
    with pytest.raises(ValueError):
        torque_clustering(X, cut_policy="sai")


def test_mass_rule_off():
    # Ablation T05: bỏ Eq. (1). Ở tầng 1, C = {8,9,10} nối luôn vào B = {3,4} với M = 3·2 = 6
    # (thay vì chờ tới tầng 2 với M = 20), nên mọi thứ gộp xong sau 2 tầng.
    t = build_tree(X_HAND, mass_rule=False)
    edges = {frozenset((int(a), int(b))): (int(l), m) for a, b, l, m in zip(t.src, t.dst, t.layer, t.M)}
    assert edges[frozenset((3, 4))] == (1, 6.0)
    assert t.n_layers == 2 and t.src.size == len(X_HAND) - 1
    # Cây vẫn là MST: tổng độ dài cạnh không đổi.
    assert np.isclose(np.sqrt(t.D).sum(), np.sqrt(build_tree(X_HAND).D).sum())
    assert torque_clustering(X_HAND, mass_rule=False).tree.n_layers == 2


@pytest.mark.parametrize("bad, msg", [
    (np.array([[0, -1.0], [-1.0, 0]]), "âm"),
    (np.array([[1.0, 2.0], [2.0, 0]]), "đường chéo"),
    (np.array([[0, 1.0], [2.0, 0]]), "đối xứng"),
    (np.array([[0, np.inf], [np.inf, 0]]), "NaN"),
])
def test_invalid_distance_matrix(bad, msg):
    with pytest.raises(ValueError, match=msg):
        build_tree(dist=bad)


def test_single_cluster_limitation():
    # Hạn chế đã biết (docs/notation.md, [mở 2] và mục 5): Eq. (6) luôn chọn L >= 1 nên dữ liệu
    # chỉ có 1 cụm vẫn bị tách. Test ghi nhận hành vi hiện tại; nếu nhóm thêm cơ chế "không cắt" thì sửa test này.
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(200, centers=1, random_state=0)
    r = torque_clustering(X)
    assert r.cut.L >= 1 and r.n_clusters >= 2
