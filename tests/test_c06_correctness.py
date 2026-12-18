"""C06: kiểm thử ví dụ tay 8 điểm và các bất biến của Torque Clustering."""

import numpy as np

from torque import _components, build_tree, torque_clustering


X_HAND_8 = np.array([0, 1, 3, 4, 8, 9, 10, 20], dtype=float)


def test_hand_8_matches_independent_reference():
    tree = build_tree(X_HAND_8)

    expected = sorted(
        [(0, 1.0, 1.0)] * 4
        + [(0, 1.0, 100.0)]
        + [(1, 4.0, 4.0)]
        + [(2, 16.0, 16.0)]
    )
    actual = sorted(
        zip(tree.layer.tolist(), tree.M.tolist(), tree.D.tolist())
    )

    assert actual == expected
    assert np.allclose(tree.tau, tree.M * tree.D)
    assert tree.src.size == len(X_HAND_8) - 1
    assert tree.n_clusters_per_layer == [8, 3, 2]
    assert tree.n_layers == 3


def test_hand_8_tree_is_spanning_tree():
    tree = build_tree(X_HAND_8)
    n_components, _ = _components(
        len(X_HAND_8),
        tree.src.tolist(),
        tree.dst.tolist(),
    )

    assert tree.src.size == len(X_HAND_8) - 1
    assert n_components == 1


def test_hand_8_known_three_clusters():
    result = torque_clustering(X_HAND_8, n_clusters=3)

    assert result.n_clusters == 3
    assert result.labels.tolist() == [0, 0, 0, 0, 1, 1, 1, 2]

def test_hand_8_automatic_cluster_selection():
    layer_result = torque_clustering(
        X_HAND_8,
        candidate="layer>=1",
        cut_policy="paper",
    )
    all_result = torque_clustering(
        X_HAND_8,
        candidate="all",
        cut_policy="paper",
    )

    assert layer_result.n_clusters == 2
    assert all_result.n_clusters == 4
