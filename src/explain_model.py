"""Step 4 (optional) — Explain the XGBoost model with SHAP values.

Uses XGBoost's built-in TreeSHAP (no `shap` package needed).
Plots are saved as PNG files in models/ instead of opening windows.
"""

import joblib
import matplotlib

matplotlib.use("Agg")  # headless: save files, don't pop up windows

import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb

from pipeline_utils import CLEAN_DATA_PATH, MODELS_DIR, XGB_MODEL_PATH, load_clean_data, train_test_split, xy

N_SAMPLES = 500  # SHAP on a sample is plenty and much faster


def explain() -> None:
    """Compute SHAP values and save global importance plots."""
    x_train, _, _, _ = train_test_split(*xy(load_clean_data(CLEAN_DATA_PATH)))
    model = joblib.load(XGB_MODEL_PATH)
    features = list(model.get_booster().feature_names)

    x_sample = x_train.iloc[:N_SAMPLES]
    # Last column is the model's base value — drop it.
    shap_values = model.get_booster().predict(xgb.DMatrix(x_sample), pred_contribs=True)[:, :-1]

    # --- Global importance (bar chart) ---
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)
    plt.figure(figsize=(8, 5))
    plt.barh(np.array(features)[order], mean_abs[order])
    plt.title(f"Feature Importance — mean |SHAP| ({len(x_sample)} patients)")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "shap_importance.png", dpi=120)
    plt.close()

    # --- Summary (beeswarm-style scatter) ---
    plt.figure(figsize=(8, 5))
    feat_matrix = np.asarray(x_sample)
    rng = np.random.default_rng(0)
    for i, feat in enumerate(features):
        jitter = rng.uniform(-0.2, 0.2, size=len(x_sample))
        plt.scatter(shap_values[:, i], i + jitter, c=feat_matrix[:, i], cmap="coolwarm", s=12, alpha=0.6)
    plt.yticks(range(len(features)), features)
    plt.xlabel("SHAP value  (pushes prediction towards diabetes ->)")
    plt.title("SHAP Summary")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "shap_summary.png", dpi=120)
    plt.close()

    print(f"SHAP plots saved -> {MODELS_DIR / 'shap_importance.png'}")
    print(f"                     {MODELS_DIR / 'shap_summary.png'}")


if __name__ == "__main__":
    explain()
