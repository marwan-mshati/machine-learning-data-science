# 01 · Building energy-efficiency regression

**Course:** CS4440 Data Science, course project · **Notebook:** [`energy_efficiency_regression.ipynb`](energy_efficiency_regression.ipynb)

Predicts the **heating load** and **cooling load** of 768 simulated buildings from eight design parameters (relative compactness, surface, wall and roof area, height, orientation, glazing area and its distribution). This is multi-output regression on the UCI Energy Efficiency dataset (Tsanas & Xifara, 2012).

## Pipeline
1. **Data quality:**
   - Missing-value check.
   - Skewness.
   - IQR and Mahalanobis-distance outliers.
   - Multicollinearity by variance inflation factor.
2. **Encoding and scaling ablation:** one-hot encoding of orientation and glazing distribution, then a comparison of no scaling, `StandardScaler` and `MinMaxScaler`.
3. **Feature selection:** F-test (k=6), RFE (k=6) and Lasso.
4. **Dimensionality reduction:** PCA keeping 95% of variance.
5. **Non-linear models:** polynomial features with Ridge regression over a grid of degree and alpha.
6. **Optimisation from scratch:** multi-output linear regression trained with **batch gradient descent written in NumPy**, tuning learning rate and L2 strength on a validation split.
7. **Diagnostics:**
   - Predicted vs actual and residuals vs fitted plots.
   - Q-Q plots.
   - **Breusch–Pagan and White tests**, which found heteroscedasticity in both targets.

## Results (test split, 154 buildings)

| Model | Avg R² | Avg adj. R² | Avg MAE |
|---|---|---|---|
| Polynomial (degree 2) linear regression, selected features | 0.9792 | 0.9747 | 0.974 |
| Ridge polynomial (degree 2, α=0.001), final model | 0.9714 | 0.9653 | 1.250 |
| One-hot encoded linear regression | 0.9079 | 0.8986 | 2.120 |
| Lasso-selected features | 0.9048 | 0.8982 | 2.213 |
| PCA (95%) + linear regression | 0.8508 | 0.8415 | 2.670 |

Final Ridge model per target: heating R² 0.9864 (MAE 0.93), cooling R² 0.9565 (MAE 1.57).

| | |
|---|---|
| ![Diagnostic plots](figures/diagnostic_plots.png) | ![PCA explained variance](figures/pca_explained_variance.png) |

## Notes
- **Data:** [`data/ENB2012_data.xlsx`](data/ENB2012_data.xlsx), from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/242/energy+efficiency) (CC BY 4.0), included with attribution.
- **Limitation:** the Ridge grid was scored on the test split. A cleaner protocol would use cross-validation on the training set. The plain degree-2 model actually ranked above the "final" Ridge model in the saved summary table.
