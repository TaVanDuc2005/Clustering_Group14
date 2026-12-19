# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo", "numpy", "scipy", "pandas", "scikit-learn"]
# ///
import marimo
app = marimo.App(width="medium")

@app.cell
def _():
    import os, sys
    from pathlib import Path
    import marimo as mo
    import pandas as pd
    return Path, mo, os, pd, sys

@app.cell
def _(Path, sys):
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_baselines import main
    return ROOT, main

@app.cell
def _(mo):
    mo.md(r"""
    # T07 – Baseline comparison

    Chạy K-means và HAC với cùng dataset, cùng metric và K thật để có đối chứng có kiểm soát.
    HDBSCAN được thêm nếu package `hdbscan` có sẵn; phương pháp này không nhận K làm đầu vào.
    Lưu ý: dùng K thật cho K-means/HAC là baseline có thông tin số cụm, không phải so sánh hoàn toàn tự động.
    """)
    return

@app.cell
def _(ROOT):
    # Chạy từ thư mục gốc repo bằng:
    # python scripts/run_baselines.py --datasets flame unbalanced atom zoo
    command = "python scripts/run_baselines.py --datasets flame unbalanced atom zoo"
    return (command,)

@app.cell
def _(mo, command):
    mo.md(f"**Lệnh chạy:** `{command}`")
    return

if __name__ == "__main__":
    app.run()
