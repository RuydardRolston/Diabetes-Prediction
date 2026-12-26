"""Step 3 (optional) — Baseline logistic regression, pure numpy.

Serves as a sanity check: the fancy XGBoost model should beat this.
No scikit-learn — its compiled extensions are blocked on this machine.
"""

import joblib
import numpy as np

from pipeline_utils import (
    BASELINE_MODEL_PATH,
    CLEAN_DATA_PATH,
    load_clean_data,
    print_report,
    train_test_split,
    xy,
)

THRESHOLD = 0.35


class LogisticRegressionNumpy:
    """Logistic regression via batch gradient descent with L2 regularisation."""

    def __init__(self, lr: float = 0.1, n_iter: int = 2000, l2: float = 1e-3):
        self.lr, self.n_iter, self.l2 = lr, n_iter, l2

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        # Standardise features (mean 0, std 1) — stored for inference too.
        self.mu_, self.sd_ = X.mean(axis=0), X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0

        Xs = np.column_stack([np.ones(len(X)), (X - self.mu_) / self.sd_])
        self.coef_ = np.zeros(Xs.shape[1])
        for _ in range(self.n_iter):
            grad = Xs.T @ (self._sigmoid(Xs @ self.coef_) - y) / len(y)
            grad[1:] += self.l2 * self.coef_[1:]
            self.coef_ -= self.lr * grad
        return self

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def predict_proba(self, X):
        Xs = np.column_stack([np.ones(len(X)), (np.asarray(X, float) - self.mu_) / self.sd_])
        p1 = self._sigmoid(Xs @ self.coef_)
        return np.column_stack([1 - p1, p1])


def train() -> LogisticRegressionNumpy:
    """Train, evaluate and save the baseline model."""
    x_train, x_test, y_train, y_test = train_test_split(*xy(load_clean_data(CLEAN_DATA_PATH)))

    model = LogisticRegressionNumpy().fit(x_train, y_train)
    print_report("Baseline Logistic Regression", y_test.to_numpy(), model.predict_proba(x_test)[:, 1], THRESHOLD)

    BASELINE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, BASELINE_MODEL_PATH)
    print(f"Model saved -> {BASELINE_MODEL_PATH}")
    return model


if __name__ == "__main__":
    train()
