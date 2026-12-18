"""Kiểm thử src/tracking.py ở chế độ không cần mạng / không cần wandb (K04)."""
import json
import os
import tempfile
import warnings

import numpy as np

import tracking as T


def test_run_name_convention():
    assert T.make_run_name("notebooks/01_synthetic.py", "FLAME", "Torque", 0) == "01_synthetic__flame__torque__s0"
    assert T.make_run_name("03_ablation", "Multi objective 1", "tc no-halo", 3) == (
        "03_ablation__multi-objective-1__tc-no-halo__s3"
    )


def test_set_seed_reproducible():
    T.set_seed(123)
    a = np.random.rand(3)
    T.set_seed(123)
    assert np.array_equal(a, np.random.rand(3))


def test_disabled_run_writes_local_json():
    with tempfile.TemporaryDirectory() as d:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tr = T.init_run(
                notebook="01_synthetic", dataset="blobs", method="torque", seed=7,
                params={"policy": "literal"}, mode="disabled", local_dir=d,
            )
        assert not tr.is_wandb
        with tr.timed():
            scores = {"acc": 1.0, "nmi": 1.0}
        out = tr.log_evaluation(scores)
        tr.log({"loss": np.float64(0.5)}, step=1)
        tr.log_table("t", ["a", "b"], [[1, np.int64(2)]])
        path = tr.finish()
        assert tr.finish() is None  # gọi lần hai không ghi lại
        assert path is not None
        assert os.path.basename(path) == "01_synthetic__blobs__torque__s7.json"
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["config"]["seed"] == 7 and data["config"]["params"] == {"policy": "literal"}
        assert out["ext/acc"] == 1.0 and data["summary"]["ext/nmi"] == 1.0
        assert "runtime_sec" in data["summary"] and data["history"][-1]["loss"] == 0.5
        assert data["history"][0]["ext/acc"] == 1.0
        assert data["tables"]["t"]["rows"] == [[1, 2]]


class _FakeRun:
    """Thay cho run W&B thật: ghi lại những gì được gửi đi."""

    def __init__(self):
        self.logged, self.summary = [], {}

    def log(self, data, step=None):
        self.logged.append(data)

    def finish(self):
        pass


def test_evaluation_goes_to_charts_and_summary():
    # Tab Charts của W&B chỉ vẽ dữ liệu gửi bằng run.log, không vẽ summary.
    run = _FakeRun()
    tr = T.Tracker("r", {}, run=run, local_dir=None)
    tr.log_evaluation({"acc": 0.5, "n_clusters_pred": 3}, runtime_sec=1)
    expected = {"ext/acc": 0.5, "n_clusters_pred": 3, "runtime_sec": 1.0}
    assert run.logged == [expected] and run.summary == expected


def test_log_figure_without_wandb_is_noop():
    T.Tracker("r", {}, run=None, local_dir=None).log_figure("f", object())


def test_missing_wandb_falls_back_to_local():
    # môi trường kiểm thử không cài wandb: phải chỉ cảnh báo, không lỗi
    try:
        import wandb  # noqa: F401
        return  # đã cài wandb thì bỏ qua (tránh tạo run thật)
    except ImportError:
        pass
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tr = T.init_run(notebook="n", dataset="d", method="m", mode="online", local_dir=d)
        assert not tr.is_wandb and any("wandb" in str(x.message) for x in w)


def test_invalid_mode_rejected():
    try:
        T.init_run(notebook="n", dataset="d", method="m", mode="bogus", local_dir=None)
    except ValueError:
        return
    raise AssertionError("cần ném ValueError")
