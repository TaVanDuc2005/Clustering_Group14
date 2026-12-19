
from pathlib import Path
import sys
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data
import torque_large


def main():
    ds = data.load_dataset("shuttle")

    # Same input preprocessing as T02
    X = ds.X
    if ds.metric == "cosine":
        X = X / np.linalg.norm(X, axis=1, keepdims=True)

    print("\n===== SHUTTLE POLICY COMPARISON =====")
    print(f"Dataset size: {len(ds.y)}")
    print(f"Metric:       {ds.metric}")
    print(f"Ground truth: {ds.n_clusters}")

    rows = []

    for policy in ["paper", "p7a", "p7b"]:
        print(f"\nRunning policy: {policy} ...")

        result = torque_large.torque_clustering_large(
            X,
            candidate="layer>=1",
            cut_policy=policy,
            metric=ds.metric,
        )

        sel = result.cut.selection
        selected_idx = sel.L - 1

        selected_tgap = (
            sel.tgap[selected_idx]
            if 0 <= selected_idx < len(sel.tgap)
            else np.nan
        )

        row = {
            "dataset": "Shuttle",
            "policy": policy,
            "true_k": ds.n_clusters,
            "predicted_k": result.n_clusters,
            "selected_l": sel.L,
            "selected_tgap": selected_tgap,
            "candidate_edges": int(np.sum(result.tree.layer >= 1)),
            "large_c_edges": int(np.sum(sel.large_mask)),
        }
        rows.append(row)

        print(
            f"K={result.n_clusters} | "
            f"L={sel.L} | "
            f"Selected TGap={selected_tgap:.8g}"
        )

    output = ROOT / "results" / "shuttle_policy_comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
