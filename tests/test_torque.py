"""Kiểm thử src/torque.py (C03): ví dụ tính tay trong docs/P03_quy_tac_gop.md và các tính chất ở mục 6."""
import os
import sys

import numpy as np
import pytest
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from torque import NOISE_LABEL, build_tree, noise_labels, torque_clustering  # noqa: E402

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
