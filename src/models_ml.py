"""Step 2 — Pure-NumPy ML models with per-patient explainability.

Implements three complementary classifiers using only NumPy so the project
runs reliably even on Windows systems where Smart App Control blocks Cython
or external DLLs (e.g. sklearn extensions or xgboost.dll):
  1. LogisticRegressionModel  — linear baseline with feature standardization
  2. RandomForestModel        — bagged CART decision trees
  3. GradientBoostedModel     — sequential gradient-boosted decision trees

Every model includes `explain_instance(x_row)` returning per-feature
contributions in log-odds / probability space so the UI can explain *why*
each patient received their risk score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


# ------------------------------------------------------- Logistic Regression --

class LogisticRegressionModel:
    """Standardized L2-regularized Logistic Regression via gradient descent."""

    name = "Logistic Regression"

    def __init__(self, lr: float = 0.08, n_iter: int = 2500, l2: float = 5e-3, class_weight_balanced: bool = True):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.class_weight_balanced = class_weight_balanced
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.feature_names_: list[str] = []

    def fit(self, X, y, feature_names: list[str] | None = None) -> "LogisticRegressionModel":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.feature_names_ = list(feature_names) if feature_names else [f"f{i}" for i in range(X_arr.shape[1])]

        self.mu_ = X_arr.mean(axis=0)
        self.sd_ = np.where(X_arr.std(axis=0) == 0, 1.0, X_arr.std(axis=0))
        Xs = np.column_stack([np.ones(len(X_arr)), (X_arr - self.mu_) / self.sd_])

        if self.class_weight_balanced:
            n_pos = max(float((y_arr == 1).sum()), 1.0)
            n_neg = max(float((y_arr == 0).sum()), 1.0)
            weights = np.where(y_arr == 1, len(y_arr) / (2.0 * n_pos), len(y_arr) / (2.0 * n_neg))
        else:
            weights = np.ones(len(y_arr))

        self.coef_ = np.zeros(Xs.shape[1])
        w_sum = weights.sum()
        for _ in range(self.n_iter):
            preds = _sigmoid(Xs @ self.coef_)
            err = (preds - y_arr) * weights
            grad = (Xs.T @ err) / w_sum
            grad[1:] += self.l2 * self.coef_[1:]
            self.coef_ -= self.lr * grad
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        Xs = np.column_stack([np.ones(len(X_arr)), (X_arr - self.mu_) / self.sd_])
        p1 = _sigmoid(Xs @ self.coef_)
        return np.column_stack([1.0 - p1, p1])

    def feature_importances(self) -> np.ndarray:
        imp = np.abs(self.coef_[1:])
        return imp / max(imp.sum(), 1e-12)

    def explain_instance(self, x_row) -> dict:
        x_arr = np.asarray(x_row, dtype=float).ravel()
        z_vals = (x_arr - self.mu_) / self.sd_
        contribs = z_vals * self.coef_[1:]
        base_log_odds = float(self.coef_[0])
        prob = float(_sigmoid(np.array([base_log_odds + contribs.sum()]))[0])
        return {
            "base_probability": float(_sigmoid(np.array([base_log_odds]))[0]),
            "predicted_probability": prob,
            "contributions": {f: float(c) for f, c in zip(self.feature_names_, contribs)},
        }


# ------------------------------------------------------------ Decision Tree --

@dataclass
class _TreeNode:
    feature: int = -1
    threshold: float = 0.0
    value: float = 0.0
    n_samples: int = 0
    gain: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None


class _DecisionTreeRegressor:
    """Fast vectorized CART regression tree used as base learner for RF and GBDT."""

    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 8, max_features: int | None = None, l2_reg: float = 1.0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.l2_reg = l2_reg
        self.root: _TreeNode | None = None
        self.feature_gains_: np.ndarray | None = None

    def fit(self, X: np.ndarray, grad: np.ndarray, hess: np.ndarray, rng: np.random.Generator) -> "_DecisionTreeRegressor":
        n_features = X.shape[1]
        self.feature_gains_ = np.zeros(n_features, dtype=float)
        idx = np.arange(len(X))
        self.root = self._build(X, grad, hess, idx, depth=0, rng=rng)
        return self

    def _leaf_value(self, grad: np.ndarray, hess: np.ndarray, idx: np.ndarray) -> float:
        return float(-grad[idx].sum() / (hess[idx].sum() + self.l2_reg))

    def _build(self, X: np.ndarray, grad: np.ndarray, hess: np.ndarray, idx: np.ndarray, depth: int, rng: np.random.Generator) -> _TreeNode:
        g_sum = float(grad[idx].sum())
        h_sum = float(hess[idx].sum())
        val = float(-g_sum / (h_sum + self.l2_reg))

        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return _TreeNode(value=val, n_samples=len(idx))

        n_features = X.shape[1]
        feat_candidates = np.arange(n_features)
        if self.max_features and self.max_features < n_features:
            feat_candidates = rng.choice(n_features, size=self.max_features, replace=False)

        parent_score = (g_sum * g_sum) / (h_sum + self.l2_reg)
        best_gain = 1e-7
        best_feat = -1
        best_thresh = 0.0
        best_left_mask = None

        for feat in feat_candidates:
            col = X[idx, feat]
            order = np.argsort(col, kind="mergesort")
            col_s = col[order]
            g_s = grad[idx[order]]
            h_s = hess[idx[order]]

            # Prefix sums for instant split evaluation across all thresholds
            g_left = np.cumsum(g_s)[:-1]
            h_left = np.cumsum(h_s)[:-1]
            g_right = g_sum - g_left
            h_right = h_sum - h_left

            # Only split between distinct feature values with >= min_samples_leaf on each side
            valid = (col_s[:-1] < col_s[1:])
            counts_left = np.arange(1, len(idx))
            valid &= (counts_left >= self.min_samples_leaf) & ((len(idx) - counts_left) >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            gains = (
                (g_left * g_left) / (h_left + self.l2_reg)
                + (g_right * g_right) / (h_right + self.l2_reg)
                - parent_score
            )
            gains = np.where(valid, gains, -np.inf)
            pos = int(np.argmax(gains))
            if gains[pos] > best_gain:
                best_gain = float(gains[pos])
                best_feat = int(feat)
                best_thresh = float(0.5 * (col_s[pos] + col_s[pos + 1]))

        if best_feat == -1:
            return _TreeNode(value=val, n_samples=len(idx))

        self.feature_gains_[best_feat] += best_gain
        left_mask = X[idx, best_feat] <= best_thresh
        left = self._build(X, grad, hess, idx[left_mask], depth + 1, rng)
        right = self._build(X, grad, hess, idx[~left_mask], depth + 1, rng)
        return _TreeNode(
            feature=best_feat,
            threshold=best_thresh,
            value=val,
            n_samples=len(idx),
            gain=best_gain,
            left=left,
            right=right,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=float)
        for i in range(len(X)):
            node = self.root
            while node.left is not None and node.right is not None:
                node = node.left if X[i, node.feature] <= node.threshold else node.right
            out[i] = node.value
        return out

    def explain_row(self, x_row: np.ndarray, scale: float = 1.0) -> tuple[float, np.ndarray]:
        """Sabbas-style exact path decomposition: sum(contribs) + root.value == leaf.value."""
        contribs = np.zeros(len(x_row), dtype=float)
        node = self.root
        base = node.value * scale
        while node.left is not None and node.right is not None:
            nxt = node.left if x_row[node.feature] <= node.threshold else node.right
            contribs[node.feature] += (nxt.value - node.value) * scale
            node = nxt
        return base, contribs


# ----------------------------------------------------------- Random Forest --

class RandomForestModel:
    """Bagged CART trees trained with balanced class weighting."""

    name = "Random Forest"

    def __init__(self, n_estimators: int = 80, max_depth: int = 5, min_samples_leaf: int = 8, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees_: list[_DecisionTreeRegressor] = []
        self.feature_names_: list[str] = []

    def fit(self, X, y, feature_names: list[str] | None = None) -> "RandomForestModel":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.feature_names_ = list(feature_names) if feature_names else [f"f{i}" for i in range(X_arr.shape[1])]
        rng = np.random.default_rng(self.random_state)

        n_samples, n_features = X_arr.shape
        max_feat = max(2, int(round(np.sqrt(n_features))))
        n_pos = max(float((y_arr == 1).sum()), 1.0)
        n_neg = max(float((y_arr == 0).sum()), 1.0)
        w = np.where(y_arr == 1, n_samples / (2.0 * n_pos), n_samples / (2.0 * n_neg))

        self.trees_ = []
        for _ in range(self.n_estimators):
            boot = rng.integers(0, n_samples, size=n_samples)
            # Squared-error gradient/hessian -> leaf value equals weighted mean target
            grad = -w[boot] * y_arr[boot]
            hess = w[boot]
            tree = _DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feat,
                l2_reg=1.0,
            ).fit(X_arr[boot], grad, hess, rng)
            self.trees_.append(tree)
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        preds = np.mean([t.predict(X_arr) for t in self.trees_], axis=0)
        p1 = np.clip(preds, 0.001, 0.999)
        return np.column_stack([1.0 - p1, p1])

    def feature_importances(self) -> np.ndarray:
        gains = np.sum([t.feature_gains_ for t in self.trees_], axis=0)
        return gains / max(gains.sum(), 1e-12)

    def explain_instance(self, x_row) -> dict:
        x_arr = np.asarray(x_row, dtype=float).ravel()
        scale = 1.0 / len(self.trees_)
        base = 0.0
        contribs = np.zeros(len(x_arr), dtype=float)
        for t in self.trees_:
            b, c = t.explain_row(x_arr, scale=scale)
            base += b
            contribs += c
        prob = float(np.clip(base + contribs.sum(), 0.001, 0.999))
        return {
            "base_probability": float(np.clip(base, 0.001, 0.999)),
            "predicted_probability": prob,
            "contributions": {f: float(c) for f, c in zip(self.feature_names_, contribs)},
        }


# ---------------------------------------------- Gradient Boosted Decision Trees --

class GradientBoostedModel:
    """XGBoost-style second-order Gradient Boosted Decision Trees (pure NumPy)."""

    name = "Gradient Boosted Trees"

    def __init__(
        self,
        n_estimators: int = 90,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 10,
        subsample: float = 0.85,
        l2_reg: float = 4.0,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.l2_reg = l2_reg
        self.random_state = random_state
        self.base_score_: float = 0.0
        self.trees_: list[_DecisionTreeRegressor] = []
        self.feature_names_: list[str] = []

    def fit(self, X, y, feature_names: list[str] | None = None) -> "GradientBoostedModel":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.feature_names_ = list(feature_names) if feature_names else [f"f{i}" for i in range(X_arr.shape[1])]
        rng = np.random.default_rng(self.random_state)

        n_samples = len(X_arr)
        n_pos = max(float((y_arr == 1).sum()), 1.0)
        n_neg = max(float((y_arr == 0).sum()), 1.0)
        # Balanced sample weights so positive diabetic cases receive fair priority
        sample_w = np.where(y_arr == 1, n_neg / n_pos, 1.0)

        pos_rate = np.clip((sample_w * y_arr).sum() / sample_w.sum(), 0.01, 0.99)
        self.base_score_ = float(np.log(pos_rate / (1.0 - pos_rate)))
        raw_preds = np.full(n_samples, self.base_score_, dtype=float)

        self.trees_ = []
        sub_n = max(int(round(self.subsample * n_samples)), self.min_samples_leaf * 2)

        for _ in range(self.n_estimators):
            probs = _sigmoid(raw_preds)
            grad = sample_w * (probs - y_arr)
            hess = sample_w * np.maximum(probs * (1.0 - probs), 1e-6)

            sub_idx = rng.choice(n_samples, size=sub_n, replace=False) if self.subsample < 1.0 else np.arange(n_samples)
            tree = _DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=None,
                l2_reg=self.l2_reg,
            ).fit(X_arr[sub_idx], grad[sub_idx], hess[sub_idx], rng)

            raw_preds += self.learning_rate * tree.predict(X_arr)
            self.trees_.append(tree)
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        raw = np.full(len(X_arr), self.base_score_, dtype=float)
        for tree in self.trees_:
            raw += self.learning_rate * tree.predict(X_arr)
        p1 = _sigmoid(raw)
        return np.column_stack([1.0 - p1, p1])

    def feature_importances(self) -> np.ndarray:
        gains = np.sum([t.feature_gains_ for t in self.trees_], axis=0)
        return gains / max(gains.sum(), 1e-12)

    def explain_instance(self, x_row) -> dict:
        """Exact tree-path decomposition in log-odds space (converted to probability impact)."""
        x_arr = np.asarray(x_row, dtype=float).ravel()
        base_log_odds = self.base_score_
        contribs = np.zeros(len(x_arr), dtype=float)
        for tree in self.trees_:
            b, c = tree.explain_row(x_arr, scale=self.learning_rate)
            base_log_odds += b
            contribs += c
        prob = float(_sigmoid(np.array([base_log_odds + contribs.sum()]))[0])
        return {
            "base_probability": float(_sigmoid(np.array([base_log_odds]))[0]),
            "predicted_probability": prob,
            "contributions": {f: float(c) for f, c in zip(self.feature_names_, contribs)},
        }


class DiabetesPipelineBundle:
    """Self-contained deployable bundle: leak-free MedianImputer + trained classifier."""

    def __init__(self, imputer, model, model_name: str, threshold: float, feature_names: list[str], feature_medians: dict[str, float]):
        self.imputer = imputer
        self.model = model
        self.model_name = model_name
        self.threshold = threshold
        self.feature_names = feature_names
        self.feature_medians = feature_medians

    def _prepare(self, X):
        import pandas as pd
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)
        return self.imputer.transform(X[self.feature_names])

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(self._prepare(X))

    def explain_patient(self, row_dict: dict) -> dict:
        """Predict risk and explain every feature's contribution in plain English."""
        import pandas as pd
        df_row = pd.DataFrame([[row_dict[f] for f in self.feature_names]], columns=self.feature_names)
        clean_row = self.imputer.transform(df_row).iloc[0]
        exp = self.model.explain_instance(clean_row.to_numpy(dtype=float))

        contribs = exp["contributions"]
        # Convert log-odds (or probability) contributions into intuitive percentage-point weights
        # using marginal sensitivity around the patient's prediction
        total_abs = sum(abs(v) for v in contribs.values()) or 1.0
        drivers = []
        for feat in self.feature_names:
            raw_val = float(row_dict[feat])
            used_val = float(clean_row[feat])
            c = contribs[feat]
            pct_share = 100.0 * abs(c) / total_abs
            med = float(self.feature_medians.get(feat, used_val))
            drivers.append({
                "feature": feat,
                "value": round(used_val, 3),
                "was_imputed": abs(raw_val - used_val) > 1e-6,
                "dataset_median": round(med, 3),
                "impact_score": round(c, 4),
                "impact_share_pct": round(pct_share, 1),
                "direction": "increases" if c > 0.01 else ("decreases" if c < -0.01 else "neutral"),
            })
        drivers.sort(key=lambda d: abs(d["impact_score"]), reverse=True)
        return {
            "diabetes_probability": round(exp["predicted_probability"], 4),
            "base_probability": round(exp["base_probability"], 4),
            "prediction": int(exp["predicted_probability"] >= self.threshold),
            "threshold": self.threshold,
            "drivers": drivers,
        }
