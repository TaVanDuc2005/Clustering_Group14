"""Kiểm thử src/data.py (C02). Không cần mạng: máy chủ được giả lập bằng một file tar nhỏ."""
import hashlib
import http.client
import io
import os
import re

import numpy as np
import pytest

import data as D
from torque import torque_clustering

LABELED = b"0,0,1\r\n0,1,1\r\n9,9,2\r\n9,8,2\r\n"
UNLABELED = b"0,0\n0,1\n9,9\n"


class FakeResponse(io.BytesIO):
    def __init__(self, body, status):
        super().__init__(body)
        self.status = status


class FakeServer:
    """Trả đúng đoạn byte theo header Range; ``replies`` ghi đè vài lần trả lời đầu."""

    def __init__(self, archive):
        self.archive, self.replies, self.calls = archive, [], 0

    def __call__(self, req, timeout=None):
        self.calls += 1
        if self.replies:
            r = self.replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return FakeResponse(*r)
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", req.get_header("Range")).groups())
        return FakeResponse(self.archive[a:b + 1], 206)


def make_spec(name, body, offset, n, metric="euclidean"):
    return D.DatasetSpec(name, name, "synthetic", name + ".txt", offset, len(body),
                         hashlib.sha256(body).hexdigest(), n, 2, 2, metric)


@pytest.fixture
def server(monkeypatch, tmp_path):
    specs = [make_spec("lab", LABELED, 512, 4), make_spec("nolab", UNLABELED, 1024, 3)]
    srv = FakeServer(b"H" * 512 + LABELED.ljust(512, b"\0") + UNLABELED.ljust(512, b"\0"))
    monkeypatch.setattr(D, "DATASETS", {s.name: s for s in specs})
    monkeypatch.setattr(D.urllib.request, "urlopen", srv)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    monkeypatch.setenv("TORQUE_DATA_DIR", str(tmp_path / "raw"))
    return srv


# ---- bảng thông tin dataset ----

def test_specs_are_consistent():
    assert len(D.dataset_names()) == 17 == len(set(D.dataset_names()))
    assert len(D.dataset_names("synthetic")) == 9 and len(D.dataset_names("real")) == 8
    for s in D.DATASETS.values():
        assert s.offset % 512 == 0  # nội dung trong file tar luôn bắt đầu ở bội số của 512
        assert re.fullmatch(r"[0-9a-f]{64}", s.sha256)
        assert s.metric in ("euclidean", "cosine")
    assert len({s.sha256 for s in D.DATASETS.values()}) == 17


def test_unknown_names():
    with pytest.raises(ValueError, match="flame"):
        D.load_dataset("khong_co")
    with pytest.raises(ValueError):
        D.dataset_names("khac")


# ---- tải ----

def test_download_then_cached(server):
    p = D.download("lab")
    assert p.read_bytes() == LABELED and server.calls == 1
    assert D.download("lab") == p and server.calls == 1  # lần hai không dùng mạng


def test_corrupted_cache_is_replaced(server):
    p = D.download("lab")
    p.write_bytes(b"x" * len(LABELED))  # cùng kích thước, khác nội dung
    assert D.download("lab").read_bytes() == LABELED and server.calls == 2


@pytest.mark.parametrize("bad", [
    OSError("mat mang"),
    http.client.IncompleteRead(b""),
    (b"<html>quota</html>", 200),          # trang báo lỗi, không phải đoạn byte
    (LABELED[:-5], 206),                   # đứt giữa chừng
    (b"x" * len(LABELED), 206),            # sai nội dung
])
def test_bad_reply_is_retried(server, bad):
    server.replies = [bad]
    assert D.download("lab").read_bytes() == LABELED and server.calls == 2


def test_gives_up_and_leaves_no_file(server):
    server.replies = [(b"x" * len(LABELED), 206)] * 3
    with pytest.raises(RuntimeError, match="tải tay"):
        D.download("lab")
    assert server.calls == 3 and os.listdir(D.data_dir()) == []
    with pytest.raises(ValueError):
        D.download("lab", retries=0)


# ---- đọc ----

def test_load_labeled_and_unlabeled(server):
    ds = D.load_dataset("lab")
    assert ds.X.tolist() == [[0, 0], [0, 1], [9, 9], [9, 8]] and ds.y.tolist() == [1, 1, 2, 2]
    ds = D.load_dataset("nolab")
    assert ds.X.shape == (3, 2) and ds.y is None


def test_load_rejects_wrong_shape(server, monkeypatch):
    monkeypatch.setitem(D.DATASETS, "lab", make_spec("lab", LABELED, 512, 5))
    with pytest.raises(ValueError, match="không khớp"):
        D.load_dataset("lab")


# ---- khoảng cách ----

def _dataset(X, metric):
    return D.Dataset(make_spec("t", b"", 0, len(X), metric), np.asarray(X, float), None)


def test_distance_matrix():
    S = D.distance_matrix(_dataset([[0, 0], [3, 4]], "euclidean"))
    assert S.tolist() == [[0, 5], [5, 0]]
    S = D.distance_matrix(_dataset([[1, 0], [0, 2], [5, 0]], "cosine"))
    np.testing.assert_allclose(S, [[0, 1, 0], [1, 0, 1], [0, 1, 0]], atol=1e-12)
    X = np.random.default_rng(0).random((60, 30))
    S = D.distance_matrix(_dataset(X, "cosine"))
    assert np.array_equal(S, S.T) and (S >= 0).all() and not np.diag(S).any()
    torque_clustering(dist=S)  # qua được phần kiểm tra đầu vào


def test_distance_matrix_refuses_huge(monkeypatch):
    monkeypatch.setattr(D, "_MAX_MATRIX_N", 3)
    with pytest.raises(ValueError, match="torque_large"):
        D.distance_matrix(_dataset(np.zeros((4, 2)), "euclidean"))


# ---- dòng lệnh ----

def test_cli(server, capsys):
    assert D.main(["lab"]) == 0 and "lab.txt" in capsys.readouterr().out
    assert D.main([]) == 0 and "flame" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        D.main(["khong_co"])
