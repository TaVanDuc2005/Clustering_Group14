"""Kiểm thử src/plots.py: vẽ được, đúng số điểm, báo lỗi khi đầu vào sai."""

import numpy as np
import pytest

from plots import cluster_grid


def _n_points(ax):
    return [len(c.get_offsets()) for c in ax.collections]


def test_grid_draws_every_point_and_hides_unused_panels(tmp_path):
    X = np.random.default_rng(0).normal(size=(50, 2))
    many = np.arange(50) % 25                      # nhiều cụm hơn số màu
    noisy = np.where(np.arange(50) < 10, -1, 0)
    fig = cluster_grid([("a", X, many), ("b", X, noisy), ("c", X, np.zeros(50)), ("d", X, many)])
    assert len(fig.axes) == 6
    assert _n_points(fig.axes[0]) == [50]
    assert _n_points(fig.axes[1]) == [10, 40]      # nhiễu vẽ riêng
    assert not fig.axes[5].axison
    fig.savefig(tmp_path / "grid.png")
    assert (tmp_path / "grid.png").stat().st_size > 0


def test_invalid_inputs():
    with pytest.raises(ValueError, match="không có gì"):
        cluster_grid([])
    with pytest.raises(ValueError, match="2 chiều"):
        cluster_grid([("a", np.zeros((5, 3)), np.zeros(5))])
    with pytest.raises(ValueError, match="một nhãn"):
        cluster_grid([("a", np.zeros((5, 2)), np.zeros(4))])
