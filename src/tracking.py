"""Log thí nghiệm lên Weights & Biases dùng chung cho mọi notebook (task K04).

(Không đặt tên logging.py vì trùng module chuẩn của Python.)

QUY ƯỚC CHUNG
-------------
Tên run : ``<notebook>__<dataset>__<method>__s<seed>``  (chữ thường, không dấu cách)
          vd. ``01_synthetic__flame__torque__s0``
Group   : tên notebook (để gom các run cùng một thí nghiệm)
Tags    : [dataset, method]
Config  : phẳng ở mức trên cùng: notebook, dataset, method, seed, môi trường
          (python/numpy/scipy/sklearn, git commit); siêu tham số nằm trong ``params``.
Metric  : tiền tố theo loại, snake_case:
            ext/acc  ext/nmi  ext/ari            (có nhãn thật)
            int/silhouette  int/dbi  int/ch      (không nhãn; dbi càng nhỏ càng tốt)
            n_clusters_pred  n_clusters_true  noise_fraction  runtime_sec
Seed    : luôn gọi ``set_seed(seed)`` trước khi chạy và ghi seed vào config.

CHẾ ĐỘ CHẠY
-----------
mode lấy từ tham số ``mode`` hoặc biến môi trường ``WANDB_MODE``:
"online" | "offline" | "disabled". Nếu chưa cài ``wandb`` hoặc mode="disabled",
code vẫn chạy bình thường và chỉ ghi file JSON cục bộ trong ``results/runs/``.
Mỗi run luôn có bản JSON cục bộ (dùng để dựng results/compare.csv khi cần).

``wandb login`` do từng người tự thực hiện (mỗi người một key); không bao giờ
commit key vào repo. Project/entity mặc định của nhóm đặt qua
``DEFAULT_PROJECT`` / ``DEFAULT_ENTITY`` hoặc ghi đè qua ``WANDB_PROJECT`` /
``WANDB_ENTITY`` hoặc đối số của ``init_run``.
"""
from __future__ import annotations

import json
import os
import platform
import random
import re
import subprocess
import time
import warnings
from contextlib import contextmanager

import numpy as np

DEFAULT_ENTITY = "hcmus-torque-clustering"
DEFAULT_PROJECT = "torque-clustering"

# Ánh xạ từ khóa của metrics.evaluate() sang tên metric chuẩn trên W&B.
METRIC_KEYS = {
    "acc": "ext/acc",
    "nmi": "ext/nmi",
    "ari": "ext/ari",
    "silhouette": "int/silhouette",
    "dbi": "int/dbi",
    "ch": "int/ch",
    "n_clusters_pred": "n_clusters_pred",
    "n_clusters_true": "n_clusters_true",
    "noise_fraction": "noise_fraction",
}


def set_seed(seed: int) -> None:
    """Cố định seed cho random, numpy và (nếu có cài) torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch là tùy chọn
        import torch  # type: ignore

        torch.manual_seed(seed)
    except Exception:  # noqa: BLE001
        pass


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "-", str(text).strip().lower()).strip("-")


def make_run_name(notebook: str, dataset: str, method: str, seed: int) -> str:
    """Tên run theo quy ước ``<notebook>__<dataset>__<method>__s<seed>``."""
    nb = os.path.splitext(os.path.basename(str(notebook)))[0]
    return "__".join([_slug(nb), _slug(dataset), _slug(method), f"s{int(seed)}"])


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def _versions() -> dict:
    info = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("scipy", "sklearn"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    return info


def build_config(*, notebook, dataset, method, seed, params=None, extra=None) -> dict:
    cfg = {
        "notebook": os.path.splitext(os.path.basename(str(notebook)))[0],
        "dataset": str(dataset),
        "method": str(method),
        "seed": int(seed),
        "params": dict(params or {}),
        "git_commit": _git_commit(),
        "env": _versions(),
    }
    cfg.update(extra or {})
    return cfg


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class Tracker:
    """Bọc một run W&B (hoặc chế độ cục bộ) với giao diện tối giản."""

    def __init__(self, name: str, config: dict, run=None, local_dir: str | None = "results/runs"):
        self.name, self.config, self._run = name, config, run
        self.local_dir = local_dir
        self.history: list[dict] = []
        self.summary: dict = {}
        self.tables: dict = {}
        self._finished = False

    @property
    def is_wandb(self) -> bool:
        return self._run is not None

    def log(self, metrics: dict, step: int | None = None) -> None:
        metrics = _jsonable(metrics)
        self.history.append({"step": step, **metrics})
        if self._run is not None:
            self._run.log(metrics, step=step)

    def log_summary(self, metrics: dict) -> None:
        metrics = _jsonable(metrics)
        self.summary.update(metrics)
        if self._run is not None:
            for k, v in metrics.items():
                self._run.summary[k] = v

    def log_evaluation(self, scores: dict, runtime_sec: float | None = None) -> dict:
        """Nhận dict từ ``metrics.evaluate`` và ghi dưới tên chuẩn của nhóm.

        Ghi cả vào history (tab Charts của W&B chỉ vẽ history) lẫn summary (bảng Runs).
        """
        out = {METRIC_KEYS[k]: v for k, v in scores.items() if k in METRIC_KEYS}
        if runtime_sec is not None:
            out["runtime_sec"] = float(runtime_sec)
        self.log(out)
        self.log_summary(out)
        return out

    def log_table(self, name: str, columns: list, rows: list) -> None:
        rows = _jsonable(rows)
        self.tables[name] = {"columns": list(columns), "rows": rows}
        if self._run is not None:
            import wandb  # type: ignore

            self._run.log({name: wandb.Table(columns=list(columns), data=rows)})

    def log_figure(self, name: str, figure) -> None:
        """Ghi một ``matplotlib.figure.Figure`` lên W&B dạng ảnh PNG (bản JSON cục bộ không lưu ảnh)."""
        if self._run is None:
            return
        import io

        import wandb  # type: ignore
        from PIL import Image  # đi kèm matplotlib

        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=150)
        buffer.seek(0)
        self._run.log({name: wandb.Image(Image.open(buffer))})

    @contextmanager
    def timed(self, key: str = "runtime_sec"):
        """``with tracker.timed(): ...`` ghi thời gian chạy (giây) vào summary."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.log_summary({key: time.perf_counter() - t0})

    def finish(self) -> str | None:
        """Đóng run và ghi bản JSON cục bộ; trả về đường dẫn file (hoặc None)."""
        if self._finished:
            return None
        self._finished = True
        path = None
        if self.local_dir:
            os.makedirs(self.local_dir, exist_ok=True)
            path = os.path.join(self.local_dir, f"{self.name}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(
                    _jsonable(
                        {
                            "name": self.name,
                            "config": self.config,
                            "summary": self.summary,
                            "history": self.history,
                            "tables": self.tables,
                        }
                    ),
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        if self._run is not None:
            self._run.finish()
        return path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.finish()
        return False


def init_run(
    *,
    notebook,
    dataset,
    method,
    seed: int = 0,
    params: dict | None = None,
    project: str | None = None,
    entity: str | None = None,
    mode: str | None = None,
    local_dir: str | None = "results/runs",
    extra_config: dict | None = None,
    extra_tags: list | None = None,
) -> Tracker:
    """Khởi tạo run theo quy ước nhóm và đặt seed."""
    set_seed(seed)
    name = make_run_name(notebook, dataset, method, seed)
    config = build_config(
        notebook=notebook, dataset=dataset, method=method, seed=seed, params=params, extra=extra_config
    )
    mode = (mode or os.environ.get("WANDB_MODE") or "online").lower()
    if mode not in {"online", "offline", "disabled"}:
        raise ValueError(f"mode không hợp lệ: {mode!r}")

    resolved_project = project or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT
    resolved_entity = entity or os.environ.get("WANDB_ENTITY") or DEFAULT_ENTITY

    run = None
    if mode != "disabled":
        try:
            import wandb  # type: ignore

            run = wandb.init(
                project=resolved_project,
                entity=resolved_entity,
                name=name,
                group=config["notebook"],
                job_type="experiment",
                tags=[_slug(dataset), _slug(method)] + list(extra_tags or []),
                config=_jsonable(config),
                mode=mode,
                reinit=True,
            )
        except ImportError:
            warnings.warn("Chưa cài wandb: chỉ ghi log cục bộ (pip install wandb).", stacklevel=2)
        except Exception as e:  # noqa: BLE001 - lỗi mạng/đăng nhập không được làm hỏng thí nghiệm
            warnings.warn(f"Không khởi tạo được W&B ({e!r}): chỉ ghi log cục bộ.", stacklevel=2)
    return Tracker(name, config, run=run, local_dir=local_dir)