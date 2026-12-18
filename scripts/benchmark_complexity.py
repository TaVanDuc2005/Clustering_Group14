"""Benchmark thời gian và số tầng của Torque Clustering cho P06."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from sklearn.datasets import make_blobs

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from torque import build_tree
from torque_large import build_tree_large


def measure(method, X, **kwargs):
    """Đo thời gian dựng cây, số tầng và số cạnh."""
    start = time.perf_counter()
    tree = method(X, **kwargs)
    elapsed = time.perf_counter() - start
    return elapsed, tree.n_layers, tree.src.size


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Torque dense và kNN + MST."
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[500, 1000, 2000, 5000, 10000, 20000],
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        default="results/complexity_benchmark.csv",
    )
    args = parser.parse_args()

    rows = []

    for n in args.sizes:
        X, _ = make_blobs(
            n_samples=n,
            centers=5,
            n_features=2,
            cluster_std=1.0,
            random_state=args.seed,
        )

        if n <= 5000:
            seconds, layers, edges = measure(build_tree, X)
            rows.append(
                ["torque_dense", n, X.shape[1], "", seconds,
                 layers, edges, args.seed]
            )

        seconds, layers, edges = measure(
            build_tree_large, X, k=args.k
        )
        rows.append(
            ["torque_knn_mst", n, X.shape[1], args.k, seconds,
             layers, edges, args.seed]
        )

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "method", "n", "d", "k", "seconds",
        "layers", "edges", "seed",
    ]

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for row in rows:
            writer.writerow(
                [row[0], row[1], row[2], row[3],
                 f"{row[4]:.6f}", row[5], row[6], row[7]]
            )

    print(f"Đã ghi {len(rows)} dòng vào {output}")


if __name__ == "__main__":
    main()
