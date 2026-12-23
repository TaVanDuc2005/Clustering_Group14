
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "pandas",
#     "scikit-learn>=1.3",
# ]
# ///

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    return Path, mo, pd, sys


@app.cell
def _(Path, sys):
    ROOT = Path(__file__).resolve().parents[1]

    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))

    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))

    from run_baselines import main

    return ROOT, main


@app.cell
def _(mo):
    mo.md(
        r"""
        # T07 – Baseline comparison

        ## Objective

        Compare Torque Clustering with conventional clustering
        methods under the same datasets and evaluation metrics.

        ## Baseline methods

        1. **KMeans** – uses the ground-truth number of clusters.
        2. **HAC-average** – hierarchical clustering with average linkage.
        3. **HAC-single** – hierarchical clustering with single linkage.
        4. **HDBSCAN** – density-based clustering without specifying K.

        ## Evaluation metrics

        - ACC: Hungarian matching.
        - NMI: geometric average.
        - ARI: Adjusted Rand Index.

        KMeans and HAC receive the ground-truth K. Therefore,
        these methods are controlled baselines rather than
        fully automatic clustering methods.
        """
    )
    return


@app.cell
def _(mo):
    run_button = mo.ui.run_button(
        label="Run baseline experiments"
    )

    run_button
    return (run_button,)


@app.cell
def _(ROOT, main, mo, run_button):
    mo.stop(not run_button.value)

    datasets = [
        "flame",
        "unbalanced",
        "atom",
        "zoo",
    ]

    output = "results/baselines.csv"

    main(
        [
            "--datasets",
            *datasets,
            "--output",
            output,
            "--seed",
            "0",
        ]
    )

    mo.md(
        f"""
        **Experiment completed.**

        Output file: `{output}`
        """
    )

    return (output,)


@app.cell
def _(ROOT, mo, output, pd):
    result_path = ROOT / output

    mo.stop(not result_path.exists())

    results = pd.read_csv(result_path)

    mo.md("## Baseline results")

    results
    return (results,)


if __name__ == "__main__":
    app.run()
