"""Tải và đọc dữ liệu của bài báo (task C02).

NGUỒN
-----
Tác giả công bố toàn bộ dữ liệu trong một file ``ALLdatasets_txt.tar`` (5,1 GB) trên
Google Drive; link nằm trong README của https://github.com/JieYangBruce/TorqueClustering.
File tar không nén, nên mỗi dataset là một đoạn byte liên tục. Module này chỉ tải đúng
đoạn cần dùng (HTTP Range) rồi kiểm tra SHA-256. Cả 17 bộ tốn khoảng 116 MB.

File tải về đặt trong ``data/raw/`` (git bỏ qua). Đổi chỗ bằng biến môi trường
``TORQUE_DATA_DIR``. File đã có và đúng SHA-256 thì không tải lại.

KHOẢNG CÁCH
-----------
Bản thảo của bài (paper/paper.pdf) không nêu khoảng cách cho dữ liệu thực. ``Dataset.metric`` ghi lựa chọn của nhóm
(lý do: docs/targets.md mục 4). Dữ liệu được giữ nguyên như file gốc, không chuẩn hóa thêm.

CÁCH DÙNG
---------
    from data import load_dataset, distance_matrix
    from torque import torque_clustering

    ds = load_dataset("zoo")
    res = torque_clustering(dist=distance_matrix(ds))

Dòng lệnh:  ``python src/data.py --all``  |  ``python src/data.py flame zoo``
"""
from __future__ import annotations

import hashlib
import http.client
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

ARCHIVE_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1cPz7KvnLCPx-j6nWOl-juOMTtIWlmW3Y&export=download&confirm=t"
)
ARCHIVE_PAGE = "https://drive.google.com/file/d/1cPz7KvnLCPx-j6nWOl-juOMTtIWlmW3Y/view"

_CHUNK = 1 << 20
_MAX_MATRIX_N = 20_000  # ma trận n x n kiểu float64 ở cỡ này tốn 3,2 GB


@dataclass(frozen=True)
class DatasetSpec:
    """Thông tin cố định của một dataset; ``offset``/``size`` là vị trí trong file tar."""

    name: str
    paper_name: str   # tên trong Table 2-4 của bài, cũng là cột dataset của results/paper_targets.csv
    group: str        # "synthetic" (T01) | "real" (T02)
    filename: str
    offset: int
    size: int
    sha256: str
    n: int
    d: int
    n_clusters: int   # số cụm thật (cột #C của Table 4)
    metric: str       # "euclidean" | "cosine"


@dataclass(frozen=True)
class Dataset:
    """Dữ liệu đã đọc: ``X`` (n, d) kiểu float; ``y`` (n,) kiểu int, hoặc None nếu không có nhãn."""

    spec: DatasetSpec
    X: np.ndarray
    y: np.ndarray | None

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def metric(self) -> str:
        return self.spec.metric

    @property
    def n_clusters(self) -> int:
        return self.spec.n_clusters


_SPECS = [
    DatasetSpec("highly_overlapping", "Highly overlapping", "synthetic", "data1.txt", 5079116800, 86607,
                "6abb0f6d123a5eec223be723f056f1348a64cfd3237aeda0c3e10c8898f353a6",
                5000, 2, 15, "euclidean"),
    DatasetSpec("flame", "FLAME", "synthetic", "data2.txt", 3584000, 3127,
                "69489598682d18b0c70aaef33b41e197689077bda1200415b72088a0b5687a94",
                240, 2, 2, "euclidean"),
    DatasetSpec("spectral_path", "Spectral-path", "synthetic", "data3.txt", 5079111680, 4200,
                "96a971495c5c0b4f772e449587f932f2b94af67b2ddd660c080b15d2e4218820",
                312, 2, 3, "euclidean"),
    DatasetSpec("unbalanced", "Unbalanced", "synthetic", "data4.txt", 3538944, 44289,
                "8f73c7772dc4fa51fded1e5fb7bb511557cea125e18e17e83748b01c58cfe398",
                2000, 2, 3, "euclidean"),
    DatasetSpec("noisy", "Noisy", "synthetic", "data5_nolabel.txt", 13150720, 66725,
                "2443593ffc96371f84dfbb265d9ee13efbecb2d8ea512b0f892d465dd33c8bdc",
                4000, 2, 5, "euclidean"),
    DatasetSpec("heterogeneous_geometric", "Heterogeneous geometric", "synthetic", "data6.txt", 4608, 6185,
                "db35b3f22ca1c706406ae9160480c04f99c405da639073bc8676d33a66e5fc0f",
                400, 2, 3, "euclidean"),
    DatasetSpec("multi_objective_1", "Multi-objective 1", "synthetic", "data7.txt", 3148279296, 22026,
                "ec53b17fe2f51307197a820e72edbd05f7fa496dd61675c5e261484a003c1a62",
                1000, 2, 4, "euclidean"),
    DatasetSpec("multi_objective_2", "Multi-objective 2", "synthetic", "data8.txt", 3499520, 21905,
                "318065c0d8e25d37bc02102acf9363e80c15c55ade10ca9e6c3063690ab1173e",
                1000, 2, 4, "euclidean"),
    DatasetSpec("multi_objective_3", "Multi-objective 3", "synthetic", "data9.txt", 217410560, 29622,
                "ab3a00ff7972185c19a6abf509fc1302966665af0fc3298fa33d753746c4197f",
                1500, 2, 6, "euclidean"),
    DatasetSpec("shuttle", "Shuttle", "real", "shuttle_withlabel.txt", 23040, 3475712,
                "a2d2682d3df0841ced5587a3067fe7137b2ef906e07581f984ecd07699b0fce5",
                58000, 9, 7, "cosine"),
    DatasetSpec("rna_seq", "RNA-seq", "real", "RNA_withlabel.txt", 217440768, 102538830,
                "d325f25b64b885701b60419741b7dcb9d08d0f17d0fbb94fdf1910d7fc03fb82",
                801, 20531, 5, "cosine"),
    DatasetSpec("haberman", "Haberman", "real", "haberman_withlabel.txt", 512, 3103,
                "b4b7a32586a5668f9f4d6dc8be9d1bc8cd4822523affb1f6b5bfc350681ef3e2",
                306, 3, 2, "cosine"),
    DatasetSpec("zoo", "Zoo", "real", "zoo_withlabel.txt", 13135360, 14469,
                "b831b790ff016d92afa732c41fc8e0ea6c5ea26ac223de50a7736d5816b910a5",
                101, 16, 7, "cosine"),
    DatasetSpec("atom", "Atom", "real", "atom_withlabel.txt", 13218816, 19684,
                "a3fddceace2446c943a090c6460c177ffad08f0192dba9affaa0f643d9210367",
                800, 3, 2, "euclidean"),
    DatasetSpec("soybean", "Soybean", "real", "soybean_withlabel.txt", 11776, 10479,
                "a93a695b96d0005272ea840cb70f24a9e7696e4f6798ddf3334ed746b54dc6a2",
                47, 21, 4, "cosine"),
    DatasetSpec("cell_track", "Cell-track", "real", "celltrack_withlabel.txt", 3522048, 16279,
                "646ed5a3a91de9a1190823126af987981cf3b1df8dc9919f4043d98ba7d0ff10",
                40, 40, 2, "euclidean"),
    DatasetSpec("cmu_pie", "CMU-PIE", "real", "cmupie_withlabel.txt", 3588096, 9546513,
                "0183bf99d12b270014433702692359c376a9bc2b49e081639ec46ef98f8eb2f9",
                2856, 1024, 68, "cosine"),
]
DATASETS: dict[str, DatasetSpec] = {s.name: s for s in _SPECS}


def dataset_names(group: str | None = None) -> list[str]:
    """Tên các dataset theo thứ tự trong bài; ``group`` = "synthetic" | "real" | None (tất cả)."""
    if group not in (None, "synthetic", "real"):
        raise ValueError('group phải là "synthetic", "real" hoặc None')
    return [s.name for s in _SPECS if group in (None, s.group)]


def get_spec(name: str) -> DatasetSpec:
    """Tra thông tin dataset theo tên; báo lỗi kèm danh sách tên hợp lệ nếu không có."""
    try:
        return DATASETS[name]
    except KeyError:
        raise ValueError(f"không có dataset {name!r}; chọn một trong: {', '.join(DATASETS)}") from None


def data_dir() -> Path:
    """Thư mục chứa file tải về: ``TORQUE_DATA_DIR`` nếu có, ngược lại là ``data/raw`` của repo."""
    env = os.environ.get("TORQUE_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parent.parent / "data" / "raw"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _is_valid(path: Path, spec: DatasetSpec) -> bool:
    return path.is_file() and path.stat().st_size == spec.size and _sha256(path) == spec.sha256


def _fetch(spec: DatasetSpec, dest: Path, timeout: float) -> None:
    """Tải đoạn byte của ``spec`` vào ``dest`` và kiểm tra; sai thì báo OSError."""
    req = urllib.request.Request(
        ARCHIVE_URL, headers={"Range": f"bytes={spec.offset}-{spec.offset + spec.size - 1}"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        # Khác 206 là máy chủ bỏ qua Range: hoặc trang HTML báo lỗi, hoặc cả file 5 GB.
        if r.status != 206:
            raise OSError(f"máy chủ trả mã {r.status} thay vì 206 (Google Drive có thể đang giới hạn lượt tải)")
        with open(dest, "wb") as f:
            left = spec.size
            while left > 0:
                block = r.read(min(_CHUNK, left))
                if not block:
                    break
                f.write(block)
                left -= len(block)
    if not _is_valid(dest, spec):
        raise OSError("file tải về sai kích thước hoặc SHA-256")


def download(name: str, *, retries: int = 3, timeout: float = 60.0) -> Path:
    """Bảo đảm file của dataset có trên máy và đúng SHA-256; trả về đường dẫn.

    File được ghi vào tên tạm rồi mới đổi tên, nên tải dở không để lại file hỏng.
    Thử lại tối đa ``retries`` lần; vẫn lỗi thì RuntimeError kèm cách tải tay.
    """
    if retries < 1:
        raise ValueError("retries phải >= 1")
    spec = get_spec(name)
    path = data_dir() / spec.filename
    if _is_valid(path, spec):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    error: Exception | None = None
    try:
        for attempt in range(retries):
            if attempt:
                time.sleep(2**attempt)
            try:
                _fetch(spec, tmp, timeout)
                os.replace(tmp, path)
                return path
            except (OSError, http.client.HTTPException) as e:  # OSError gồm URLError, HTTPError, timeout
                error = e
    finally:
        tmp.unlink(missing_ok=True)
    raise RuntimeError(
        f"không tải được {spec.filename} sau {retries} lần: {error}. "
        f"Có thể tải tay từ {ARCHIVE_PAGE}, giải nén rồi chép file này vào {path.parent}"
    ) from error


def load_dataset(name: str) -> Dataset:
    """Tải (nếu cần) và đọc một dataset. File là CSV; cột cuối là nhãn, trừ bộ ``noisy``."""
    spec = get_spec(name)
    table = np.loadtxt(download(name), delimiter=",", ndmin=2)
    has_label = table.shape[1] == spec.d + 1
    if table.shape[0] != spec.n or table.shape[1] not in (spec.d, spec.d + 1):
        raise ValueError(f"{spec.filename}: kích thước {table.shape} không khớp ({spec.n}, {spec.d})")
    X, y = (table[:, :-1].copy(), table[:, -1].astype(int)) if has_label else (table, None)
    return Dataset(spec=spec, X=X, y=y)


def distance_matrix(ds: Dataset) -> np.ndarray:
    """Ma trận khoảng cách n x n theo ``ds.metric``, dùng cho ``torque_clustering(dist=...)``.

    Ép đối xứng, không âm và đường chéo bằng 0, vì cosine tính bằng số thực có thể lệch cỡ 1e-16.
    Bộ quá lớn (shuttle) báo lỗi thay vì làm đầy RAM; dùng ``src/torque_large.py`` cho bộ đó.
    """
    n = len(ds.X)
    if n > _MAX_MATRIX_N:
        raise ValueError(
            f"{ds.name} có {n} điểm, ma trận khoảng cách cần khoảng {n * n * 8 / 1e9:.0f} GB; dùng torque_large"
        )
    S = cdist(ds.X, ds.X, ds.metric)
    S = np.maximum((S + S.T) / 2, 0.0)
    np.fill_diagonal(S, 0.0)
    return S


def main(argv: list[str] | None = None) -> int:
    """Dòng lệnh: không tham số thì liệt kê, có tên hoặc ``--all`` thì tải."""
    import argparse
    import sys

    # Console Windows có thể dùng bảng mã không in được tiếng Việt.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Tải dữ liệu của bài báo Torque Clustering.")
    parser.add_argument("names", nargs="*", help="tên dataset")
    parser.add_argument("--all", action="store_true", help="tải tất cả")
    args = parser.parse_args(argv)
    names = dataset_names() if args.all else args.names
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        parser.error(f"không có dataset: {', '.join(unknown)}; chọn trong: {', '.join(DATASETS)}")
    if not names:
        for s in _SPECS:
            mark = "x" if _is_valid(data_dir() / s.filename, s) else " "
            print(f"[{mark}] {s.name:24s} {s.group:10s} n={s.n:<6d} d={s.d:<6d} K={s.n_clusters:<3d} {s.metric}")
        return 0
    for n in names:
        print(f"{n}: {download(n)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
