# 02 · Breast-cancer diagnosis: SVM vs deep neural network

**Course:** CS-4120 Machine Learning (Winter 2026), **team project.** Team: Marwan Mshati, Minas Kaldes, Farag Khaled, Youssef Mahmoud.
**Notebook:** [`svm_vs_mlp_breast_cancer.ipynb`](svm_vs_mlp_breast_cancer.ipynb)

The project compares a classical model and a deep-learning model on the same preprocessing pipeline and the same split. The task is to classify breast-mass fine-needle aspirates as benign or malignant from 30 nuclear-morphology features (Breast Cancer Wisconsin Diagnostic, 569 samples, 357 benign / 212 malignant).

## Method
- Stratified 80/20 split. The `StandardScaler` is fitted on the training set only.
- **SVM:** `GridSearchCV` over C, gamma and kernel with 5-fold stratified CV, scored on F1. Best: RBF, C=10, gamma=0.01, CV F1 0.9698.
- **MLP (Keras):** 30 → 64 → 32 → 16 → 1, with batch normalisation, dropout, the Adam optimiser, and early stopping (patience 15; it stopped after 46 epochs).
- **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices, training and inference time, and model size.

## Results (test set, 114 samples)

| Metric | SVM (RBF) | MLP |
|---|---|---|
| Accuracy | 0.9825 | 0.9737 |
| F1 | 0.9756 | 0.9630 |
| Precision | 1.0000 | 1.0000 |
| Recall | 0.9524 | 0.9286 |
| ROC-AUC | 0.9960 | 0.9960 |
| Train time | 0.43 s | 8.95 s |

| | | |
|---|---|---|
| ![Confusion matrices](figures/confusion_matrices.png) | ![ROC curves](figures/roc_curves.png) | ![MLP training curves](figures/mlp_training_curves.png) |

Both models made **no false positives**. The errors are missed malignant cases, the clinically costly kind, which is why recall is reported next to accuracy.

## Notes
- **Data:** download the Kaggle CSV export of the [UCI WDBC dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (it has `id` and `diagnosis` columns) and save it as `data/data.csv`. `sklearn.datasets.load_breast_cancer` holds the same data in another format.
- The notebook's execution counts are out of order. The team's written report quotes a later run (MLP accuracy 0.9912). Only the notebook's own saved outputs are quoted here.
- Both models are library implementations (scikit-learn, TensorFlow/Keras).
