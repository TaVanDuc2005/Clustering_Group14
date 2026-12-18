"""Toàn bộ code vẽ hình của nhóm (gom một chỗ, xem README mục "Lưu ý thư viện").

Mỗi hàm trả về ``matplotlib.figure.Figure`` và không gọi ``plt.show()``; notebook tự hiển thị.
"""
from __future__ import annotations

import math

import numpy as np
from matplotlib.figure import Figure

NOISE_COLOR = "0.6"
# 20 màu phân biệt được; nhiều cụm hơn thì lặp lại.
_PALETTE = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#bcbd22",
    "#17becf", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173", "#3182bd", "#e6550d",
    "#31a354", "#756bb1", "#636363", "#fd8d3c",
)


def scatter_clusters(ax, X, labels, *, noise_label: int = -1, size: float = 5.0) -> None:
    """Vẽ dữ liệu 2D tô màu theo cụm; điểm mang ``noise_label`` vẽ dấu x màu xám."""
    X, labels = np.asarray(X), np.asarray(labels)
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("chỉ vẽ được dữ liệu 2 chiều")
    if labels.shape != (len(X),):
        raise ValueError("labels phải có đúng một nhãn cho mỗi điểm")
    noise = labels == noise_label
    if noise.any():
        ax.scatter(*X[noise].T, s=size, c=NOISE_COLOR, marker="x", linewidths=0.5)
    _, index = np.unique(labels[~noise], return_inverse=True)
    ax.scatter(*X[~noise].T, s=size, c=[_PALETTE[i % len(_PALETTE)] for i in index], linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])


def cluster_grid(items, *, ncols: int = 3, panel: float = 3.0) -> Figure:
    """Lưới hình phân cụm. ``items``: danh sách ``(tiêu đề, X, labels)``."""
    items = list(items)
    if not items:
        raise ValueError("không có gì để vẽ")
    ncols = min(ncols, len(items))
    nrows = math.ceil(len(items) / ncols)
    fig = Figure(figsize=(panel * ncols, panel * nrows), layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
    for ax, (title, X, labels) in zip(axes, items):
        scatter_clusters(ax, X, labels)
        ax.set_title(title, fontsize=9)
    for ax in axes[len(items):]:
        ax.axis("off")
    return fig
