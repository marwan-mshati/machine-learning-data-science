import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles



def train_val_test_split(X, y, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-12

    np.random.seed(seed)
    m = X.shape[0]
    indices = np.random.permutation(m)

    train_end = int(train_ratio * m)
    val_end = train_end + int(val_ratio * m)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    return X_train, y_train, X_val, y_val, X_test, y_test



def polynomial_features(X, degree):
    x1 = X[:, 0]
    x2 = X[:, 1]

    features = [np.ones(X.shape[0])]

    for total_degree in range(1, degree + 1):
        for i in range(total_degree + 1):
            j = total_degree - i
            features.append((x1 ** i) * (x2 ** j))

    return np.column_stack(features)



def fit_normalization(X):
    mu = np.mean(X[:, 1:], axis=0)
    sigma = np.std(X[:, 1:], axis=0)
    sigma[sigma == 0] = 1.0
    return mu, sigma


def apply_normalization(X, mu, sigma):
    X_norm = X.copy()
    X_norm[:, 1:] = (X_norm[:, 1:] - mu) / sigma
    return X_norm



def sigmoid(z):
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z))
    )


def compute_cost(X, y, theta, lam):
    m = len(y)
    h = sigmoid(X @ theta)
    h = np.clip(h, 1e-12, 1 - 1e-12)

    cost = (-1.0 / m) * np.sum(y * np.log(h) + (1 - y) * np.log(1 - h))
    reg = (lam / (2 * m)) * np.sum(theta[1:] ** 2)

    return cost + reg


def compute_gradient(X, y, theta, lam):
    m = len(y)
    h = sigmoid(X @ theta)

    grad = (1.0 / m) * (X.T @ (h - y))
    grad[1:] += (lam / m) * theta[1:]

    return grad


def gradient_descent(X, y, alpha, lam, num_iters=3000, tol=1e-8):
    n = X.shape[1]
    theta = np.zeros(n)
    cost_history = []

    for i in range(num_iters):
        cost = compute_cost(X, y, theta, lam)
        cost_history.append(cost)

        grad = compute_gradient(X, y, theta, lam)
        new_theta = theta - alpha * grad

        if np.linalg.norm(new_theta - theta) < tol:
            theta = new_theta
            cost_history.append(compute_cost(X, y, theta, lam))
            break

        theta = new_theta

    return theta, cost_history


def predict_proba(X, theta):
    return sigmoid(X @ theta)


def predict(X, theta, threshold=0.5):
    return (predict_proba(X, theta) >= threshold).astype(int)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)



def train_one_model(X_train_raw, y_train, X_val_raw, y_val, degree, lam, alpha, num_iters=3000):
    X_train_poly = polynomial_features(X_train_raw, degree)
    X_val_poly = polynomial_features(X_val_raw, degree)

    mu, sigma = fit_normalization(X_train_poly)
    X_train = apply_normalization(X_train_poly, mu, sigma)
    X_val = apply_normalization(X_val_poly, mu, sigma)

    theta, cost_history = gradient_descent(X_train, y_train, alpha, lam, num_iters=num_iters)

    val_cost = compute_cost(X_val, y_val, theta, lam)
    val_pred = predict(X_val, theta)
    val_acc = accuracy(y_val, val_pred)

    return {
        "theta": theta,
        "mu": mu,
        "sigma": sigma,
        "degree": degree,
        "lambda": lam,
        "alpha": alpha,
        "cost_history": cost_history,
        "val_cost": val_cost,
        "val_acc": val_acc
    }



def hyperparameter_search(X_train_raw, y_train, X_val_raw, y_val,
                          degree_list, lambda_list, alpha_list, num_iters=3000):
    results = []
    best_model = None
    best_val_cost = np.inf

    for degree in degree_list:
        for lam in lambda_list:
            for alpha in alpha_list:
                model = train_one_model(
                    X_train_raw, y_train,
                    X_val_raw, y_val,
                    degree, lam, alpha,
                    num_iters=num_iters
                )
                results.append(model)

                print(f"d={degree}, lambda={lam}, alpha={alpha}, "
                      f"val_cost={model['val_cost']:.6f}, val_acc={model['val_acc']:.4f}")

                if model["val_cost"] < best_val_cost:
                    best_val_cost = model["val_cost"]
                    best_model = model

    return best_model, results



def retrain_final_model(X_train_raw, y_train, X_val_raw, y_val, degree, lam, alpha, num_iters=3000):
    X_trainval_raw = np.vstack([X_train_raw, X_val_raw])
    y_trainval = np.concatenate([y_train, y_val])

    X_trainval_poly = polynomial_features(X_trainval_raw, degree)
    mu, sigma = fit_normalization(X_trainval_poly)
    X_trainval = apply_normalization(X_trainval_poly, mu, sigma)

    theta, cost_history = gradient_descent(X_trainval, y_trainval, alpha, lam, num_iters=num_iters)

    return {
        "theta": theta,
        "mu": mu,
        "sigma": sigma,
        "degree": degree,
        "lambda": lam,
        "alpha": alpha,
        "cost_history": cost_history
    }



def evaluate_on_test(X_test_raw, y_test, final_model):
    degree = final_model["degree"]
    theta = final_model["theta"]
    mu = final_model["mu"]
    sigma = final_model["sigma"]
    lam = final_model["lambda"]

    X_test_poly = polynomial_features(X_test_raw, degree)
    X_test = apply_normalization(X_test_poly, mu, sigma)

    test_cost = compute_cost(X_test, y_test, theta, lam)
    test_pred = predict(X_test, theta)
    test_acc = accuracy(y_test, test_pred)

    return test_cost, test_acc, test_pred



def plot_dataset(X, y, title):
    plt.figure(figsize=(6, 5))
    plt.scatter(X[y == 0, 0], X[y == 0, 1], marker='o', label='Class 0')
    plt.scatter(X[y == 1, 0], X[y == 1, 1], marker='x', label='Class 1')
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_cost_history(cost_history, title):
    plt.figure(figsize=(6, 4))
    plt.plot(cost_history)
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.title(title)
    plt.grid(True)
    plt.show()


def plot_decision_boundary(X, y, model, title):
    degree = model["degree"]
    theta = model["theta"]
    mu = model["mu"]
    sigma = model["sigma"]

    x1_min, x1_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    x2_min, x2_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx1, xx2 = np.meshgrid(
        np.linspace(x1_min, x1_max, 300),
        np.linspace(x2_min, x2_max, 300)
    )

    grid = np.c_[xx1.ravel(), xx2.ravel()]
    grid_poly = polynomial_features(grid, degree)
    grid_poly = apply_normalization(grid_poly, mu, sigma)

    probs = predict_proba(grid_poly, theta).reshape(xx1.shape)

    plt.figure(figsize=(6, 5))
    plt.scatter(X[y == 0, 0], X[y == 0, 1], marker='o', label='Class 0')
    plt.scatter(X[y == 1, 0], X[y == 1, 1], marker='x', label='Class 1')
    plt.contour(xx1, xx2, probs, levels=[0.5])
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()



def run_experiment(noise=0.10, random_state=1):
    X, y = make_circles(n_samples=500, noise=noise, factor=0.5, random_state=random_state)

    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(
        X, y,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=42
    )

    degree_list = [2, 3, 4, 5]
    lambda_list = [0.0, 0.1]
    alpha_list = [0.03, 0.1]

    print("=" * 60)
    print(f"Hyperparameter tuning for noise = {noise}")
    best_model, all_results = hyperparameter_search(
        X_train, y_train,
        X_val, y_val,
        degree_list, lambda_list, alpha_list,
        num_iters=3000
    )

    print("\nBest hyperparameters chosen from validation set:")
    print(f"Best degree (d) = {best_model['degree']}")
    print(f"Best lambda (λ) = {best_model['lambda']}")
    print(f"Best alpha (α)  = {best_model['alpha']}")
    print(f"Best validation cost = {best_model['val_cost']:.6f}")
    print(f"Best validation accuracy = {best_model['val_acc']:.4f}")

    final_model = retrain_final_model(
        X_train, y_train,
        X_val, y_val,
        best_model["degree"],
        best_model["lambda"],
        best_model["alpha"],
        num_iters=3000
    )

    test_cost, test_acc, test_pred = evaluate_on_test(X_test, y_test, final_model)

    print("\nFinal evaluation on test set after retraining on Train + Validation:")
    print(f"Test cost     = {test_cost:.6f}")
    print(f"Test accuracy = {test_acc:.4f}")

    plot_dataset(X, y, f"make_circles Dataset (noise = {noise})")
    plot_cost_history(final_model["cost_history"], f"Cost History After Final Training (noise = {noise})")
    plot_decision_boundary(X, y, final_model, f"Decision Boundary (noise = {noise})")

    return {
        "noise": noise,
        "best_degree": best_model["degree"],
        "best_lambda": best_model["lambda"],
        "best_alpha": best_model["alpha"],
        "val_cost": best_model["val_cost"],
        "val_acc": best_model["val_acc"],
        "test_cost": test_cost,
        "test_acc": test_acc
    }



def noise_analysis():
    noise_values = [0.05, 0.15, 0.25]
    summary = []

    for noise in noise_values:
        result = run_experiment(noise=noise, random_state=1)
        summary.append(result)

    print("\n" + "=" * 60)
    print("Noise Analysis Summary")
    print("=" * 60)
    print("Noise\tBest d\tBest λ\tBest α\tVal Acc\tTest Acc")

    for r in summary:
        print(f"{r['noise']:.2f}\t{r['best_degree']}\t{r['best_lambda']}\t"
              f"{r['best_alpha']}\t{r['val_acc']:.4f}\t{r['test_acc']:.4f}")

    print("\nComment on noise effect:")
    print("As the noise increases, the classes overlap more and classification becomes harder.")
    print("For low noise, a higher polynomial degree can fit the circular pattern well.")
    print("For higher noise, very high degrees may overfit noisy points,")
    print("so a smaller degree or stronger regularization usually becomes better.")

    return summary



if __name__ == "__main__":
    run_experiment(noise=0.10, random_state=1)

    noise_analysis()