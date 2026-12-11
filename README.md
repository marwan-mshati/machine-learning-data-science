# Machine Learning and Data Science Projects

Projects from my final-year Machine Learning, Data Science and Combinatorial Optimisation courses (BSc Computer Science, University of Prince Edward Island, Cairo Campus, 2025–2026). They cover:

- regression and classification;
- feature selection and dimensionality reduction;
- classical models compared with a neural network;
- algorithms written from scratch in NumPy and plain Python.

Every notebook is kept **as it was last run for the course**, saved outputs included. Only the data-file paths were changed from my local folders to relative `data/` paths. The numbers below are copied from those saved outputs. Section 06 is the exception: it was a script with no saved output, so I re-ran it once in December 2026.

| # | Project | Methods | Key result (from the saved outputs) |
|---|---|---|---|
| 01 | [Building energy-efficiency regression](01-energy-efficiency-regression/) | Diagnostics (outliers, VIF, heteroscedasticity tests), scaling ablation, F-test/RFE/Lasso selection, PCA, polynomial + Ridge, **gradient descent written in NumPy** | Degree-2 polynomial models: average R² 0.97–0.98 over both targets, vs 0.91 for linear baselines (heating R² up to 0.989) |
| 02 | [Breast-cancer diagnosis: SVM vs deep MLP](02-breast-cancer-svm-vs-mlp/) *(team project)* | Stratified split, CV grid search on F1, Keras MLP with batch-norm, dropout, early stopping, ROC analysis | SVM: accuracy 0.9825, F1 0.9756, AUC 0.9960. MLP: accuracy 0.9737, F1 0.9630, AUC 0.9960 |
| 03 | [Feature selection for wine-quality regression](03-feature-selection-wine-quality/) | Eight filter methods (incl. **hand-written Fisher score**), RFE, **hand-written forward selection**, Lasso | No method beat the full-feature baseline (RMSE 0.6245), an honest negative result |
| 04 | [High-dimensional analysis: PCA, SVD and Kernel PCA](04-dimensionality-reduction-pca-kpca/) | Correlation analysis, PCA via eigendecomposition **checked against an SVD**, PCA before logistic regression, RBF Kernel PCA gamma sweep | 10 of 30 components keep 95.2% of variance; test accuracy 0.9649 → 0.9737 with PCA |
| 05 | [SVM kernels vs Naive Bayes](05-svm-kernels-vs-naive-bayes/) | Linear/polynomial/RBF SVM sweeps, coefficient importance, learning curve, Multinomial NB | Linear SVM (C=0.1) accuracy 0.9825 vs Naive Bayes 0.8158 |
| 06 | [Regularised logistic regression from scratch](06-logistic-regression-from-scratch/) | **NumPy-only** sigmoid, cost, gradient, batch gradient descent, polynomial features, train/validation/test protocol, noise study | Test accuracy 1.00 / 0.96 / 0.93 / 0.82 at noise 0.05 / 0.10 / 0.15 / 0.25 |
| 07 | [Maximum flow (Edmonds–Karp)](07-max-flow-edmonds-karp/) | Residual graph with reverse edges, BFS shortest augmenting paths, O(VE²) analysis | Plain Python, no graph libraries |

## What is mine

- **Projects 03 to 07 are individual coursework.**
- **Project 02 was a four-person team project** (CS-4120 Machine Learning). Team: Marwan Mshati, Minas Kaldes, Farag Khaled, Youssef Mahmoud.
- **Project 01 was the CS4440 Data Science course project.**
- Where a notebook uses a library model (scikit-learn, Keras), the library is credited and I make no claim to have implemented it. The from-scratch parts are named explicitly above and in each folder's README.

## Datasets

All datasets are public. Only the small UCI Energy Efficiency file (77 KB) is included. The others are linked in each folder with download instructions.

| Dataset | Used in | Source | Licence |
|---|---|---|---|
| Energy Efficiency (ENB2012) | 01 | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/242/energy+efficiency) | CC BY 4.0 |
| Breast Cancer Wisconsin (Diagnostic) | 02, 04, 05 | [UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (the notebooks read the Kaggle CSV export, `data.csv`) | CC BY 4.0 |
| Wine Quality (red) | 03 | [UCI](https://archive.ics.uci.edu/dataset/186/wine+quality) | CC BY 4.0 |
| `make_circles` (synthetic) | 04, 06 | scikit-learn | — |

## Running the notebooks

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Put the downloaded CSV files in each project's `data/` folder under the names given in its README. Project 02 also needs TensorFlow. The notebooks were written with Python 3.12, scikit-learn 1.x and TensorFlow 2.x.

The notebooks were **not re-executed** for this repository. The saved outputs are the original runs. Section 06 was re-run once with its own environment (NumPy 2.4, scikit-learn 1.8, Matplotlib 3.10), and section 07 was re-run with its built-in test case.

## Known limitations (kept as submitted)

- **01:** the Ridge degree and alpha grid was scored on the test split. The gradient-descent tuning used a proper validation split. The reported Ridge figures are therefore slightly optimistic.
- **02:** the notebook's execution counts are out of order (the data-loading cell was re-run separately). The team's written report gives results from a later run (MLP accuracy 0.9912). Only the notebook's own saved outputs are quoted here.
- **04, 05:** the Kernel PCA accuracies in 04 are training accuracies on synthetic data. The final comparison cell in 05 prints numbers typed from the earlier cells.
