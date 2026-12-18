"""Benchmark thời gian và số tầng của Torque Clustering cho P06."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import make_blobs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from torque import build_tree
from torque_large import build_tree_large


def measure(method, X, **kwargs):
    start = time.perf_counter()
    tree = method(X, **kwargs)
    elapsed = time.perf_counter() - start
    return elapsed, tree.n_layers, tree.src.size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[500, 1000, 2000, 5000])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/complexity_benchmark.csv")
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
            rows.append({
                "method": "torque_dense",
                "n": n,
                "d": X.shape[1],
                "k": "",
                "seconds": f"{seconds:.6f}",
                "layers": layers,
                "edges": edges,
                "seed": args.seed,
            })

        seconds, layers, edges = measure(build_tree_large, X, k=args.k)
        rows.append({
            "method": "torque_knn_mst",
            "n": n,
            "d": X.shape[1],
            "k": args.k,
            "seconds": f"{seconds:.6f}",
            "layers": layers,
            "edges": edges,
            "seed": args.seed,
        })

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as f:
        fields = ["method", "n", "d", "k", "seconds", "layers", "edges", "seed"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Đã ghi {len(rows)} dòng vào {output}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
