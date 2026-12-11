# 03 · Feature selection for wine-quality regression

**Course:** CS4440 Data Science, Assignment 3 (individual) · **Notebook:** [`feature_selection_wine_quality.ipynb`](feature_selection_wine_quality.ipynb)

Can a smaller feature set predict the quality score (0–10) of 1,599 Portuguese red wines from 11 physicochemical measurements as well as all of them? This notebook compares three families of feature selection, each feeding the same linear regression.

- **Filter methods:**
  - absolute correlation;
  - variance threshold;
  - ANOVA F;
  - chi² on binned features;
  - mutual information;
  - decision-tree Gini importance;
  - mean absolute deviation;
  - a **Fisher score written by hand**.

  The methods' rankings are then combined into one rank table.
- **Wrapper methods:** RFE and a **forward selection written by hand**, scored with 5-fold cross-validation.
- **Embedded method:** Lasso (α=0.01).

## Result

| Method | Features | Test RMSE |
|---|---|---|
| Baseline (all features) | 11 | **0.6245** |
| Variance threshold | 11 | 0.6245 |
| abs(corr) ≥ 0.05 | 10 | 0.6252 |
| Lasso | 8 | 0.6269 |
| Forward selection (5) | 5 | 0.6283 |
| Combined filter rank (top 7) | 7 | 0.6295 |
| RFE (5) | 5 | 0.6745 |

**Finding:** no method improved on the full model. Forward selection matched it within 0.004 RMSE using five features, a simpler model at almost no cost.

| | |
|---|---|
| ![Model comparison](figures/model_comparison.png) | ![Lasso coefficients](figures/lasso_coefficients.png) |

**Data:** download `winequality-red.csv` from the [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) (CC BY 4.0) into `data/`. The file is semicolon-separated.
