# Draft report sections – Chí Thành

> Bản thảo các phần được giao cho Chí Thành. Cần ghép với Method, Ablation, Dataset mới và phần tổng thể của nhóm trước khi xuất báo cáo cuối 10–15 trang.

## 2. Introduction

Clustering is a fundamental unsupervised learning task that aims to organize data into groups without relying on class labels during model fitting. Real-world datasets often contain clusters with different shapes, sizes, and densities, together with noise and outliers. These characteristics make it difficult for a single geometric assumption or a manually selected number of clusters to work consistently.

Hierarchical clustering provides a useful representation of nested group structures, but conventional agglomerative methods depend strongly on the selected linkage criterion and commonly require a user-defined cut level to obtain the final partition. Density Peak Clustering (DPC) offers a density-oriented alternative, yet identifying cluster centers from a decision graph can require non-trivial manual judgment and may be difficult when local density is heterogeneous. FINCH reduces parameter dependence by using first-neighbor relations, but nearest-neighbor relations alone may create undesirable mergers.

Yang and Lin propose Torque Clustering (TC), which constructs a hierarchical structure by merging a cluster with a nearest neighboring cluster under a mass constraint. Each generated connection is characterized by a mass term and an inter-cluster distance; their product, called torque, is used to identify anomalous connections for tree cutting. The method further includes automatic cluster-number estimation and a halo/noise identification step. The paper evaluates TC on synthetic and real-world datasets and compares it with a broad set of clustering methods.

This project reproduces the main experimental results using an independent implementation, studies discrepancies between the reproduced and reported values, and extends the evaluation through controlled baselines, ablation experiments, and an additional dataset. Our implementation also explores a k-nearest-neighbor graph and minimum-spanning-tree route for larger datasets. The report distinguishes results directly reproduced from the paper from implementation choices introduced by the group.

## 4.1 Strengths and 4.2 Assumptions

### Strengths supported by the current evidence
1. **Strong reproduction on the synthetic benchmark.** The current result file reports matching predicted cluster counts on all nine synthetic datasets; labeled datasets also show NMI/ACC values that match the paper to the displayed precision in most cases.
2. **Broad benchmark coverage.** The implementation evaluates nine synthetic and eight real datasets from the paper's released collection, and reports NMI, ACC, ARI, Silhouette, DBI, CH, noise fraction, and runtime where applicable.
3. **Explicit scalability path.** The repository contains a separate kNN+MST implementation that avoids constructing a dense n×n distance matrix, together with tests and a complexity benchmark.
4. **Reproducibility engineering.** Dataset metadata includes dimensions, metric choices, SHA-256 hashes, and a shared tracking interface; the test suite provides regression and correctness checks.

### Assumptions and conditions that affect results
- The chosen distance metric meaningfully represents similarity for the dataset. The paper does not fully specify every real-data metric/normalization detail, so some choices are implementation decisions.
- Tie-breaking among equal distances is stable or has limited impact. Shuttle permutation results indicate that ordering/ties can affect the resulting hierarchy.
- The selected candidate-edge policy and cut policy are appropriate. The group uses `candidate="layer>=1"` and `cut_policy="paper"`; this choice should be disclosed because it was selected after inspecting reported results.
- The mass relation is a useful proxy for distinguishing within-cluster and between-cluster mergers across varying densities.
- The halo definition (largest connected component within a final cluster) is appropriate for identifying noise in the evaluated datasets.

## 5.1 Reproduction experiments and 5.2 Discrepancy analysis

The current repository contains two main experiment notebooks. On the nine synthetic datasets, the reproduced cluster count matches the paper's reported count for all nine. On the eight real-world datasets, five reproduce the reported K, NMI, and ACC to four decimal places. The three discrepancies are Shuttle, Haberman, and Zoo.

Haberman is the most substantial mismatch: the paper reports three clusters, whereas the current implementation returns 95. Its ACC is 0.0359 and ARI is 0.0013, indicating a severely fragmented partition. Although its NMI is higher than the paper's value, this should not be interpreted as superior clustering because NMI alone does not penalize every over-fragmentation pattern in the same way as ARI and ACC.

For Shuttle, the implementation returns three clusters rather than four. ACC is close to the reported value, while NMI is lower. The repository includes a row-permutation experiment, which indicates sensitivity to tie-breaking when equal distances occur. For Zoo, the predicted number of clusters matches, but ACC is lower, showing that agreement in K does not guarantee identical assignments.

These discrepancies should be interpreted cautiously. The paper's reported experimental details do not fully determine every preprocessing and distance choice, and the group has not directly executed the original MATLAB P-code implementation. Therefore, the current evidence identifies plausible factors—distance metric, normalization, tie-breaking, and tree-cut configuration—but does not isolate a single causal explanation. Further controlled runs are required before making a definitive attribution.

## 1. Summary

This project studies and independently implements Torque Clustering, a hierarchical clustering method that combines nearest-neighbor relations with cluster mass and a torque-based criterion. The current reproduction matches the reported cluster counts on all nine synthetic datasets and matches all three principal reported quantities on five of eight real-world datasets. The largest discrepancy occurs on Haberman, where the implementation produces substantial over-fragmentation. The repository also includes a kNN+MST implementation for larger datasets and a test suite for core components.

## 6. Conclusion

The reproduction results support the effectiveness of the implementation on the tested synthetic datasets, while the real-world experiments reveal that the final partition can remain sensitive to metric choices, ties, and cutting decisions. In particular, the Haberman and Shuttle results show that automatic cluster-number selection is not uniformly reliable under all data conditions. The kNN+MST route provides a practical scalability direction, but its approximation and tie-handling behavior must be evaluated separately from the exact dense-distance implementation.

The next steps are to complete the controlled baseline and ablation experiments, test an external dataset, and run sensitivity analyses for the discrepant real-world cases. All claims in the final report should be tied to the final CSV/W&B runs and should clearly separate paper-specified procedures from group implementation choices.

## 7. References

[1] J. Yang and C.-T. Lin, “Autonomous Clustering by Fast Find of Mass and Distance Peaks,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 47, no. 7, pp. 5336–5349, Jul. 2025, doi: 10.1109/TPAMI.2025.3535743.

[2] A. Rodriguez and A. Laio, “Clustering by fast search and find of density peaks,” *Science*, vol. 344, no. 6191, pp. 1492–1496, 2014.

[3] S. C. Johnson, “Hierarchical clustering schemes,” *Psychometrika*, vol. 32, pp. 241–254, 1967.

[4] S. Sarfraz, V. Sharma, and R. Stiefelhagen, “Efficient parameter-free clustering using first neighbor relations,” in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.
