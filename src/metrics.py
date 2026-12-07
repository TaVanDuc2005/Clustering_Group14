"""Độ đo đánh giá phân cụm (task C01).

Có nhãn thật : ACC (Hungarian), NMI, ARI.
Không nhãn   : Silhouette (càng lớn càng tốt), Davies-Bouldin (càng NHỎ càng tốt),
               Calinski-Harabasz (càng lớn càng tốt).

Quy ước và các điểm bài báo KHÔNG nêu rõ (nhóm tự chọn, ghi lại để báo cáo):

* NMI: bài báo chỉ trích dẫn Strehl & Ghosh (2002) [48], không viết công thức.
  Strehl & Ghosh chuẩn hóa bằng căn bậc hai tích hai entropy, tức
  ``average_method="geometric"`` trong scikit-learn. Mặc định của sklearn là
  "arithmetic", nên ở đây mặc định được đặt lại là "geometric". Đây là suy luận
  từ tài liệu trích dẫn, chưa được bài báo xác nhận; hai cách chuẩn hóa cho
  số khác nhau khi số cụm dự đoán lệch số cụm thật.
* Điểm nhiễu (halo): bài báo không nói ACC/NMI được tính trên φ hay có xử lý
  riêng điểm nhiễu. Ở đây nhãn nhiễu (``noise_label``) mặc định được coi như một
  nhãn cụm bình thường; đặt ``exclude_noise=True`` để loại các điểm đó khỏi phép tính.
* Số cụm dự đoán khác số cụm thật (vd. COIL-100: 129 so với 100) vẫn được hỗ trợ:
  ACC dùng Hungarian trên ma trận chữ nhật, cụm dự đoán không được ghép tính là sai.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

__all__ = [
    "contingency_matrix",
    "clustering_accuracy",
    "nmi",
    "ari",
    "external_scores",
    "internal_scores",
    "evaluate",
]


def _labels_1d(y, name: str) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1 chiều, nhận được shape {y.shape}")
    if y.size == 0:
        raise ValueError(f"{name} rỗng")
    return y


def _check_pair(y_true, y_pred):
    y_true = _labels_1d(y_true, "y_true")
    y_pred = _labels_1d(y_pred, "y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"độ dài khác nhau: {y_true.shape} và {y_pred.shape}")
    return y_true, y_pred


def contingency_matrix(y_true, y_pred) -> np.ndarray:
    """Ma trận C[i, j] = số mẫu có nhãn thật thứ i và nhãn dự đoán thứ j.

    Nhãn có thể là số nguyên bất kỳ (kể cả -1) hoặc chuỗi.
    """
    y_true, y_pred = _check_pair(y_true, y_pred)
    t = np.unique(y_true, return_inverse=True)[1].ravel()
    p = np.unique(y_pred, return_inverse=True)[1].ravel()
    mat = np.zeros((t.max() + 1, p.max() + 1), dtype=np.int64)
    np.add.at(mat, (t, p), 1)
    return mat


def clustering_accuracy(y_true, y_pred) -> float:
    """ACC = (1/n) * max_{ghép 1-1} sum_i C[i, sigma(i)], giải bằng thuật toán Hungarian."""
    mat = contingency_matrix(y_true, y_pred)
    rows, cols = linear_sum_assignment(mat, maximize=True)
    return float(mat[rows, cols].sum() / mat.sum())


def nmi(y_true, y_pred, average_method: str = "geometric") -> float:
    """NMI; mặc định chuẩn hóa kiểu Strehl-Ghosh (xem docstring module)."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return float(normalized_mutual_info_score(y_true, y_pred, average_method=average_method))


def ari(y_true, y_pred) -> float:
    """Adjusted Rand Index (có thể âm; 0 ~ ngẫu nhiên, 1 = trùng khớp)."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return float(adjusted_rand_score(y_true, y_pred))


def external_scores(
    y_true,
    y_pred,
    *,
    nmi_average: str = "geometric",
    noise_label=None,
    exclude_noise: bool = False,
) -> dict:
    """ACC, NMI, ARI cùng số cụm dự đoán và tỉ lệ nhiễu."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    n_total = y_pred.size
    noise_frac = float(np.mean(y_pred == noise_label)) if noise_label is not None else 0.0
    if noise_label is not None and exclude_noise:
        keep = y_pred != noise_label
        y_true, y_pred = y_true[keep], y_pred[keep]
    if y_pred.size == 0:
        raise ValueError("không còn mẫu nào sau khi loại nhiễu")
    labels = np.unique(y_pred)
    if noise_label is not None:
        labels = labels[labels != noise_label]
    return {
        "acc": clustering_accuracy(y_true, y_pred),
        "nmi": nmi(y_true, y_pred, nmi_average),
        "ari": ari(y_true, y_pred),
        "n_clusters_pred": int(labels.size),
        "n_clusters_true": int(np.unique(y_true).size),
        "noise_fraction": noise_frac,
        "n_evaluated": int(y_pred.size),
        "n_total": int(n_total),
    }


def internal_scores(
    X,
    y_pred,
    *,
    noise_label=None,
    exclude_noise: bool = False,
    sample_size: int | None = None,
    random_state: int = 0,
) -> dict:
    """Silhouette / DBI / CH. Trả về NaN nếu chỉ có <2 cụm hoặc mỗi mẫu một cụm.

    ``sample_size`` chỉ áp dụng cho Silhouette (O(n^2)); dùng cho dữ liệu lớn
    như Shuttle (58 000 mẫu). DBI và CH luôn tính trên toàn bộ.
    """
    X = np.asarray(X, dtype=float)
    y_pred = _labels_1d(y_pred, "y_pred")
    if X.ndim != 2 or X.shape[0] != y_pred.shape[0]:
        raise ValueError(f"X shape {X.shape} không khớp với y_pred {y_pred.shape}")
    if noise_label is not None and exclude_noise:
        keep = y_pred != noise_label
        X, y_pred = X[keep], y_pred[keep]
    k = np.unique(y_pred).size
    out = {"silhouette": float("nan"), "dbi": float("nan"), "ch": float("nan")}
    if k < 2 or k >= y_pred.size:
        return out
    out["silhouette"] = float(
        silhouette_score(X, y_pred, sample_size=sample_size, random_state=random_state)
    )
    out["dbi"] = float(davies_bouldin_score(X, y_pred))
    out["ch"] = float(calinski_harabasz_score(X, y_pred))
    return out


def evaluate(X, y_true, y_pred, **kwargs) -> dict:
    """Gộp độ đo trong/ngoài. ``y_true=None`` (vd. dataset Noisy) thì chỉ tính độ đo trong.

    kwargs hợp lệ: nmi_average, noise_label, exclude_noise, sample_size, random_state.
    """
    internal_keys = {"noise_label", "exclude_noise", "sample_size", "random_state"}
    external_keys = {"nmi_average", "noise_label", "exclude_noise"}
    unknown = set(kwargs) - internal_keys - external_keys
    if unknown:
        raise TypeError(f"tham số không hợp lệ: {sorted(unknown)}")
    res = internal_scores(X, y_pred, **{k: v for k, v in kwargs.items() if k in internal_keys})
    if y_true is not None:
        res.update(
            external_scores(y_true, y_pred, **{k: v for k, v in kwargs.items() if k in external_keys})
        )
    return res
