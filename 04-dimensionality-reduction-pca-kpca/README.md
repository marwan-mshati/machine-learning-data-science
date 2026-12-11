# 04 · High-dimensional analysis: PCA, SVD and Kernel PCA

**Course:** CS4440 Data Science, Assignment 4 (individual) · **Notebook:** [`pca_svd_kernel_pca.ipynb`](pca_svd_kernel_pca.ipynb)

1. **Correlation structure** of the 30 WDBC features: 21 feature pairs have |r| > 0.9.
2. **PCA:** scree plot, cumulative variance and component loadings. **10 components keep 95.21%** of the variance.
3. **SVD check:** the PCA eigenvalues are recomputed from `np.linalg.svd` of the centred data and verified to equal σ²/(n−1) to numerical precision. This shows how PCA and the SVD relate.
4. **Effect on a classifier:** logistic regression on all 30 features vs on 10 principal components.

   | Input | Test accuracy | Generalisation gap |
   |---|---|---|
   | 30 features | 0.9649 | 0.0219 |
   | 10 PCs | 0.9737 | 0.0131 |

5. **Kernel PCA:** on concentric circles (`make_circles`), linear PCA leaves the classes inseparable (accuracy 0.4975). RBF Kernel PCA with γ=10 makes them linearly separable (0.9050 training accuracy). γ=50 over-localises (0.75).

| | | |
|---|---|---|
| ![Scree plot](figures/scree_plot.png) | ![PC1 vs PC2](figures/pc1_pc2_projection.png) | ![Kernel PCA gamma sweep](figures/kernel_pca_gamma_sweep.png) |

**Data:** same `data/data.csv` as [project 02](../02-breast-cancer-svm-vs-mlp/). The circles are generated synthetically.
