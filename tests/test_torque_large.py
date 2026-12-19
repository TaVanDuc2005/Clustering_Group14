"""Kiểm thử src/torque_large.py (C05): bản kNN + MST phải cho cùng cây gộp với build_tree (C03)."""

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist

import torque_large as TL
from torque import NOISE_LABEL, build_tree, noise_labels, torque_clustering
from torque_large import build_tree_large, mst_knn, torque_clustering_large

FIELDS = ("src", "dst", "layer", "mass_src", "mass_dst")


def _same_tree(a, b):
    assert a.n_nodes == b.n_nodes and a.n_layers == b.n_layers
    assert a.n_clusters_per_layer == b.n_clusters_per_layer
    for f in FIELDS:
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    assert np.allclose(a.M, b.M) and np.allclose(a.D, b.D)


def _data(seed):
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(2, 300)), int(rng.integers(1, 5))
    if seed % 2:
        return rng.normal(size=(n, d))
    centers = rng.normal(scale=8, size=(int(rng.integers(1, 6)), d))
    return np.vstack([c + rng.normal(scale=0.7, size=(n // len(centers) + 1, d)) for c in centers])


def _is_spanning_tree(n, u, v):
    if len(u) != n - 1:
        return False
    k, _ = connected_components(coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)), directed=False)
    return k == 1


@pytest.mark.parametrize("seed", range(12))
def test_mst_is_exact(seed):
    X = _data(seed)
    u, v, w = mst_knn(X, k=5)
    assert _is_spanning_tree(len(X), u, v)
    assert np.allclose(w, np.linalg.norm(X[u] - X[v], axis=1))
    assert np.isclose(w.sum(), minimum_spanning_tree(cdist(X, X)).sum())


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("mass_rule", [True, False])
def test_same_tree_as_build_tree(seed, mass_rule):
    X = _data(seed)
    _same_tree(build_tree(X, mass_rule=mass_rule), build_tree_large(X, mass_rule=mass_rule))


def test_hand_example():
    X = np.array([0, 1, 3, 4, 8, 9, 10, 20, 21], dtype=float)
    _same_tree(build_tree(X), build_tree_large(X))


@pytest.mark.parametrize("k", [1, 2, 7, 50, 1000])
def test_k_only_changes_speed(k):
    X = _data(3)
    _same_tree(build_tree(X), build_tree_large(X, k=k))


def test_complement_tree_path(monkeypatch):
    # Ép mọi thành phần lớn dùng KD-tree trên phần bù (nhánh dành cho dữ liệu rất lớn).
    monkeypatch.setattr(TL, "_MAX_K", 4)
    X = _data(4)
    _same_tree(build_tree(X), build_tree_large(X, k=1))


def test_complement_tree_path_default_threshold():
    # Hai cụm xa nhau, mỗi cụm lớn hơn _MAX_K điểm: nhánh phần bù chạy với ngưỡng thật.
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(1500, 2)), rng.normal(size=(1500, 2)) + 100])
    assert len(X) // 2 > TL._MAX_K
    _same_tree(build_tree(X), build_tree_large(X))


def test_query_blocks_do_not_change_result(monkeypatch):
    X = _data(4)
    expected = build_tree(X)
    for block in (1, 50):
        monkeypatch.setattr(TL, "_QUERY_BLOCK", block)
        _same_tree(expected, build_tree_large(X, k=1))


def _tied_data():
    from sklearn.datasets import make_blobs
    grid = np.array([(i, j) for i in range(20) for j in range(20)], dtype=float)
    yield grid
    for seed in range(10):
        yield np.round(make_blobs(300, centers=3, cluster_std=0.8, random_state=seed)[0])


def test_ties_give_spanning_tree_of_same_length():
    # Có hòa: thứ tự gộp, M và số cụm CÓ THỂ khác build_tree (docs/C05_du_lieu_lon.md mục 2),
    # nhưng cây luôn là cây khung và tập độ dài cạnh giống nhau (mọi MST có cùng tập độ dài).
    for X in _tied_data():
        a, b = build_tree(X), build_tree_large(X)
        assert _is_spanning_tree(len(X), b.src, b.dst)
        assert np.allclose(np.sort(a.D), np.sort(b.D))


def _kruskal(X):
    """MST duy nhất theo thứ tự (khoảng cách làm tròn, chỉ số nhỏ, chỉ số lớn), tính vét cạn."""
    n = len(X)
    i, j = np.triu_indices(n, 1)
    level = np.rint(cdist(X, X)[i, j] / TL._tie_step(X))
    comp, edges = np.arange(n), set()
    for t in np.lexsort((j, i, level)):
        a, b = comp[i[t]], comp[j[t]]
        if a != b:
            comp[comp == a] = b
            edges.add((int(i[t]), int(j[t])))
    return edges


@pytest.mark.parametrize("k", [1, 10])
def test_mst_with_ties_matches_brute_force(k):
    rng = np.random.default_rng(0)
    for X in (
        np.array([(i, j) for i in range(12) for j in range(12)], dtype=float) * 0.1,
        np.round(rng.normal(size=(150, 2)), 1),
        rng.integers(0, 2, (120, 6)) / 3,                      # nhiều điểm trùng
        np.vstack([rng.integers(0, 5, (60, 2)), rng.integers(0, 5, (60, 2)) + 60]) / 3,
    ):
        u, v, _ = mst_knn(X, k=k)
        assert {(min(e), max(e)) for e in zip(u.tolist(), v.tolist())} == _kruskal(X)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_rounding_noise_does_not_change_tree(metric, monkeypatch):
    # Mô phỏng máy khác: cùng dữ liệu, tọa độ lệch cỡ 1e-16 (PR #16: Shuttle ra K khác nhau theo máy).
    rng = np.random.default_rng(1)
    X = rng.integers(1, 9, (300, 3)) / 7
    ref = build_tree_large(X, metric=metric)
    unit_rows = TL._unit_rows
    for _ in range(5):
        noise = 1 + rng.integers(-2, 3, X.shape) * 2.0 ** -53
        if metric == "cosine":
            monkeypatch.setattr(TL, "_unit_rows", lambda A, e=noise: unit_rows(A) * e)
            _same_tree(ref, build_tree_large(X, metric=metric))
        else:
            _same_tree(ref, build_tree_large(X * noise))


@pytest.mark.parametrize("repeat", [2, 3, 10])
def test_duplicate_points(repeat):
    # Điểm trùng: MST không duy nhất, nhưng trên dữ liệu này M và D vẫn giống build_tree.
    rng = np.random.default_rng(0)
    X = np.repeat(rng.normal(size=(40, 2)), repeat, axis=0)
    u, v, w = mst_knn(X, k=2)
    assert _is_spanning_tree(len(X), u, v)
    # Không dùng scipy minimum_spanning_tree làm tham chiếu: nó coi ô bằng 0 là "không có cạnh".
    assert np.isclose(w.sum(), np.sqrt(build_tree(X).D).sum())
    t = build_tree_large(X)
    ref = build_tree(X)
    assert _is_spanning_tree(len(X), t.src, t.dst) and np.isclose(np.sqrt(t.D).sum(), w.sum())
    assert np.allclose(np.sort(t.M), np.sort(ref.M)) and np.allclose(np.sort(t.D), np.sort(ref.D))


@pytest.mark.parametrize("candidate", ["all", "layer>=1"])
@pytest.mark.parametrize("cut_policy", ["paper", "p7a", "p7b"])
def test_same_labels_as_torque_clustering(candidate, cut_policy):
    from sklearn.datasets import make_moons
    X, _ = make_moons(300, noise=0.05, random_state=11)
    a = torque_clustering(X, candidate=candidate, cut_policy=cut_policy)
    b = torque_clustering_large(X, candidate=candidate, cut_policy=cut_policy)
    assert np.array_equal(a.labels, b.labels) and np.array_equal(a.labels_noise, b.labels_noise)


def _cosine_dist(X):
    S = np.clip(cdist(X, X, "cosine"), 0, None)
    S = (S + S.T) / 2
    np.fill_diagonal(S, 0)
    return S


def _cosine_data(seed):
    # Từ 3 chiều trở lên và lệch khỏi gốc tọa độ, để hướng của các điểm không trùng nhau.
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(20, 300)), int(rng.integers(3, 8))
    centers = rng.normal(scale=3, size=(4, d))
    X = centers[rng.integers(0, 4, n)] + rng.normal(size=(n, d))
    return X * rng.uniform(0.1, 10, size=(n, 1))     # độ dài khác nhau, cosine không đổi


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("mass_rule", [True, False])
def test_cosine_same_tree_as_distance_matrix(seed, mass_rule):
    X = _cosine_data(seed)
    a = build_tree(dist=_cosine_dist(X), mass_rule=mass_rule)
    b = build_tree_large(X, metric="cosine", mass_rule=mass_rule)
    _same_tree(a, b)
    assert np.allclose(a.D, b.D, rtol=1e-6, atol=0)   # D rất nhỏ nên phải so tương đối


@pytest.mark.parametrize("candidate", ["all", "layer>=1"])
def test_cosine_same_labels(candidate):
    X = _cosine_data(1)
    a = torque_clustering(dist=_cosine_dist(X), candidate=candidate)
    b = torque_clustering_large(X, metric="cosine", candidate=candidate)
    assert np.array_equal(a.labels, b.labels) and np.array_equal(a.labels_noise, b.labels_noise)


def test_cosine_hand_value_and_scale():
    # Góc 60 độ: d_cos = 1 - 0.5 = 0.5, D = 0.25; không phụ thuộc độ dài vector, không tràn số.
    X = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    for s in (1.0, 1e-200, 1e200):
        assert np.isclose(build_tree_large(X * [[1.0], [s]], metric="cosine").D[0], 0.25)


def test_metric_invalid_inputs():
    with pytest.raises(ValueError, match="dòng toàn số 0"):
        build_tree_large([[0.0, 0.0], [1.0, 2.0]], metric="cosine")
    with pytest.raises(ValueError, match="metric phải"):
        torque_clustering_large(np.zeros((5, 2)), metric="manhattan")


def test_known_k():
    X = _data(0)
    assert torque_clustering_large(X, n_clusters=3).n_clusters == 3


def test_small_and_invalid_inputs():
    t1 = build_tree_large(np.zeros((1, 2)))
    assert t1.src.size == 0 and t1.n_layers == 0
    t2 = build_tree_large(np.array([[0.0], [1.0]]))
    assert t2.src.size == 1 and t2.D[0] == 1.0
    with pytest.raises(ValueError):
        build_tree_large(np.zeros((0, 2)))
    with pytest.raises(ValueError):
        build_tree_large([[0.0, np.nan], [1.0, 2.0]])
    with pytest.raises(ValueError):
        torque_clustering_large(np.zeros((5, 2)), candidate="sai")
    for k in (0, -3):
        with pytest.raises(ValueError, match="k phải"):
            build_tree_large(np.zeros((5, 2)), k=k)


def test_larger_data_runs():
    # 20 000 điểm: bản n x n cần ma trận 3.2 GB; bản này chỉ O(n k).
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(20000, centers=4, cluster_std=0.5, random_state=0)
    r = torque_clustering_large(X, cut_policy="p7a")
    assert r.tree.src.size == len(X) - 1
    assert r.n_clusters >= 2


def _noise_labels_loop(labels, halo):
    # Cài đặt cũ (lặp theo từng cụm) để đối chiếu bản vector hóa.
    out, sizes = labels.copy(), np.bincount(halo)
    for k in np.unique(labels):
        comps = np.unique(halo[labels == k])
        core = comps[np.argmax(sizes[comps])]
        out[(labels == k) & (halo != core)] = NOISE_LABEL
    return out


def test_noise_labels_vectorized_matches_loop():
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = int(rng.integers(1, 60))
        L = rng.integers(0, rng.integers(1, 6), n)
        H = rng.integers(0, rng.integers(1, 10), n)
        assert np.array_equal(noise_labels(L, H), _noise_labels_loop(L, H))
