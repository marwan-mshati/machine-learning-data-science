# 06 · Regularised logistic regression from scratch

**Context:** Machine Learning coursework (individual) · **Script:** [`logistic_regression.py`](logistic_regression.py)

A binary classifier written with **NumPy only**. scikit-learn is used only to generate the `make_circles` data.

- A numerically stable sigmoid, the L2-regularised cross-entropy cost and its gradient. The bias term is not regularised.
- Batch gradient descent with a tolerance-based stopping rule and a recorded cost history.
- Polynomial feature mapping of (x₁, x₂) up to degree *d*, with z-score normalisation fitted on the training data only.
- A 60/20/20 train/validation/test split. Grid search over degree d ∈ {2,3,4,5}, λ ∈ {0, 0.1} and α ∈ {0.03, 0.1} on the validation set, then retraining on train + validation and a single evaluation on the test set.
- A **noise study**: the whole protocol repeated as the class overlap grows.

## Results (re-run December 2026, output in [`results/run_output.txt`](results/run_output.txt))

| Noise | Best d | Best λ | Best α | Validation acc. | Test acc. |
|---|---|---|---|---|---|
| 0.05 | 3 | 0.0 | 0.1 | 1.00 | 1.00 |
| 0.10 | 3 | 0.0 | 0.1 | 0.98 | 0.96 |
| 0.15 | 3 | 0.0 | 0.1 | 0.92 | 0.93 |
| 0.25 | 2 | 0.0 | 0.1 | 0.88 | 0.82 |

As noise increases the classes overlap and the best degree drops, because higher-degree boundaries start fitting noise.

| | |
|---|---|
| ![Decision boundary, noise 0.10](results/decision_boundary_noise_0.10.png) | ![Decision boundary, noise 0.25](results/decision_boundary_noise_0.25.png) |

```bash
pip install numpy matplotlib scikit-learn
python logistic_regression.py
```
