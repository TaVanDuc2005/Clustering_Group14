"""Kiểm thử src/metrics.py (C01).

Các giá trị kỳ vọng được tính tay hoặc bằng cài đặt độc lập (theo công thức
từ ma trận contingency), không gọi lại sklearn để so với chính nó.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import metrics as M  # noqa: E402


# ---------- cài đặt tham chiếu độc lập ----------
def _ref_nmi_geometric(a, b):
    c = M.contingency_matrix(a, b).astype(float)
    n = c.sum()
    pa, pb = c.sum(1) / n, c.sum(0) / n
    pij = c / n
    nz = pij > 0
    mi = (pij[nz] * np.log(pij[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return mi / math.sqrt(ha * hb)


def _ref_ari(a, b):
    c = M.contingency_matrix(a, b)
    comb2 = lambda x: x * (x - 1) / 2.0  # noqa: E731
    n = c.sum()
    sum_ij = comb2(c).sum()
    sum_a, sum_b = comb2(c.sum(1)).sum(), comb2(c.sum(0)).sum()
    expected = sum_a * sum_b / comb2(n)
    return (sum_ij - expected) / (0.5 * (sum_a + sum_b) - expected)


# ---------- ACC ----------
def test_acc_perfect_under_permutation():
    assert M.clustering_accuracy([0, 0, 1, 1, 2, 2], [2, 2, 0, 0, 1, 1]) == 1.0


def test_acc_hand_computed():
    # C = [[2,1],[0,3]] -> ghép tốt nhất 2+3 = 5 trên 6
    assert math.isclose(M.clustering_accuracy([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]), 5 / 6)


def test_acc_more_predicted_clusters_than_true():
    # C = [[2,2,0],[0,0,2]] -> 2 + 2 = 4 trên 6; cụm dự đoán thừa tính là sai
    assert math.isclose(M.clustering_accuracy([0, 0, 0, 0, 1, 1], [0, 0, 1, 1, 2, 2]), 4 / 6)


def test_acc_fewer_predicted_clusters_than_true():
    # C = [[2,0],[2,0],[0,2]] -> 2 + 2 = 4 trên 6
    assert math.isclose(M.clustering_accuracy([0, 0, 1, 1, 2, 2], [0, 0, 0, 0, 1, 1]), 4 / 6)


def test_acc_string_and_negative_labels():
    assert M.clustering_accuracy(["a", "a", "b", "b"], [-1, -1, 5, 5]) == 1.0


# ---------- NMI / ARI so với cài đặt độc lập ----------
def test_nmi_ari_match_reference_on_random_labelings():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(30, 200))
        a = rng.integers(0, int(rng.integers(2, 6)), n)
        b = rng.integers(0, int(rng.integers(2, 9)), n)
        if np.unique(a).size < 2 or np.unique(b).size < 2:
            continue
        assert math.isclose(M.nmi(a, b), _ref_nmi_geometric(a, b), rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(M.ari(a, b), _ref_ari(a, b), rel_tol=1e-9, abs_tol=1e-12)


def test_nmi_default_is_geometric_not_arithmetic():
    a = [0, 0, 0, 0, 1, 1]
    b = [0, 0, 1, 1, 2, 2]  # lệch số cụm nên hai cách chuẩn hóa phải khác nhau
    assert not math.isclose(M.nmi(a, b), M.nmi(a, b, "arithmetic"), rel_tol=1e-6)


def test_perfect_and_permuted_give_one():
    a = [0, 0, 1, 1, 2, 2]
    b = [1, 1, 2, 2, 0, 0]
    assert math.isclose(M.nmi(a, b), 1.0) and math.isclose(M.ari(a, b), 1.0)


# ---------- độ đo trong ----------
def _blobs(seed=1):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 0.3, (60, 2)), rng.normal(5, 0.3, (60, 2))])
    y = np.array([0] * 60 + [1] * 60)
    return X, y


def test_internal_scores_rank_good_over_shuffled():
    X, y = _blobs()
    good = M.internal_scores(X, y)
    bad = M.internal_scores(X, np.random.default_rng(2).permutation(y))
    assert good["silhouette"] > 0.8 > bad["silhouette"]
    assert good["dbi"] < bad["dbi"]  # DBI càng nhỏ càng tốt
    assert good["ch"] > bad["ch"]


def test_internal_scores_degenerate_returns_nan():
    X, _ = _blobs()
    out = M.internal_scores(X, np.zeros(len(X), dtype=int))
    assert all(math.isnan(v) for v in out.values())


# ---------- nhiễu ----------
def test_noise_label_default_counts_as_cluster_and_exclude_drops_it():
    y_true = np.array([0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, -1, -1])
    keep = M.external_scores(y_true, y_pred, noise_label=-1)
    drop = M.external_scores(y_true, y_pred, noise_label=-1, exclude_noise=True)
    # -1 được xem là cụm thứ ba: C = [[2,0,0],[0,2,2]] -> ghép 2 + 2 = 4 trên 6
    assert math.isclose(keep["acc"], 4 / 6)
    assert keep["n_clusters_pred"] == 2 and math.isclose(keep["noise_fraction"], 2 / 6)
    assert drop["n_evaluated"] == 4 and math.isclose(drop["acc"], 1.0)


def test_evaluate_without_ground_truth_only_internal():
    X, y = _blobs()
    out = M.evaluate(X, None, y)
    assert set(out) == {"silhouette", "dbi", "ch"}


def test_input_validation():
    for bad in (lambda: M.clustering_accuracy([0, 1], [0]), lambda: M.nmi([[0, 1]], [[0, 1]])):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("cần ném ValueError")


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
