"""T09: generate Torque decision graph, TGap and merge-layer plots.

Run from repository root:
    python scripts/make_t09_figures.py --dataset flame
Requires dataset download (src/data.py) and matplotlib.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from data import load_dataset, distance_matrix
from torque import torque_clustering

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",default="flame")
    ap.add_argument("--outdir",default="figures")
    args=ap.parse_args()
    ds=load_dataset(args.dataset)
    result=torque_clustering(dist=distance_matrix(ds),candidate="layer>=1",cut_policy="paper")
    tree=result.tree
    out=ROOT/args.outdir; out.mkdir(parents=True,exist_ok=True)
    # Decision graph: mass-product vs squared inter-cluster distance, log scale for readability.
    fig,ax=plt.subplots(figsize=(7,5))
    sc=ax.scatter(tree.D,tree.M,c=tree.layer,cmap="viridis",s=22,alpha=.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("D = d(Γᵢ, Γⱼ)²"); ax.set_ylabel("M = θᵢ θⱼ")
    ax.set_title(f"Torque decision graph – {ds.spec.paper_name}")
    fig.colorbar(sc,ax=ax,label="Merge layer")
    fig.tight_layout(); fig.savefig(out/f"t09_decision_graph_{ds.name}.png",dpi=220); plt.close(fig)
    # TGap: sorted torque values with candidate cutoff marked.
    tau=np.sort(tree.tau)[::-1]
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.plot(np.arange(1,len(tau)+1),tau,marker=".",markersize=3,linewidth=1)
    ax.set_yscale("log"); ax.set_xlabel("Edge rank (descending torque)")
    ax.set_ylabel("τ = M × D"); ax.set_title(f"Sorted torque / TGap – {ds.spec.paper_name}")
    fig.tight_layout(); fig.savefig(out/f"t09_tgap_{ds.name}.png",dpi=220); plt.close(fig)
    # Number of components at the start of each merge layer.
    counts=np.asarray(tree.n_clusters_per_layer)
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.step(np.arange(len(counts)),counts,where="post")
    ax.set_yscale("log"); ax.set_xlabel("Merge layer"); ax.set_ylabel("Number of components")
    ax.set_title(f"Hierarchical merge layers – {ds.spec.paper_name}")
    fig.tight_layout(); fig.savefig(out/f"t09_merge_layers_{ds.name}.png",dpi=220); plt.close(fig)
    print("Predicted clusters:",result.n_clusters)
    print("Saved T09 figures to",out)
if __name__=="__main__": main()
