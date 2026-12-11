# 05 · SVM kernels vs Naive Bayes

**Course:** CS-4120 Machine Learning, Assignment 3 (individual) · **Notebook:** [`svm_kernels_vs_naive_bayes.ipynb`](svm_kernels_vs_naive_bayes.ipynb)

This notebook compares support vector machines with linear, polynomial and RBF kernels against Multinomial Naive Bayes on the Breast Cancer Wisconsin data.

- **SVM sweeps:** C for every kernel, degree for the polynomial kernel and γ for RBF.
- **Linear-SVM feature importance:** the size of each coefficient.
- **Learning curve:** test accuracy as the training set grows.
- **Multinomial Naive Bayes:** on min-max-scaled features, sweeping α and the class prior.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Linear SVM, C=0.1 | 0.9825 | 1.000 | 0.9524 | 0.9756 |
| Multinomial NB, α=0.5, no fitted prior | 0.8158 | 0.733 | 0.7857 | 0.7586 |

The linear kernel beat the polynomial and RBF kernels, which suggests the classes are close to linearly separable in this feature space. Naive Bayes is likely hurt by its independence assumption, since many features are strongly correlated (see [project 04](../04-dimensionality-reduction-pca-kpca/)).

| | |
|---|---|
| ![Confusion matrices](figures/confusion_matrices.png) | ![Training-size curve](figures/training_size_curve.png) |

**Data:** `data/data.csv`, as in project 02. Hyperparameters were compared on the test split, which is a limitation of this assignment.
