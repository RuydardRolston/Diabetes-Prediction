"""Step 3 — Detailed model training, 5-fold cross-validation, testing, and reporting.

Trains three models on the leak-free 80% training split, runs 5-fold stratified
cross-validation, evaluates both train and unseen test performance (to verify
generalization / absence of overfitting), sweeps decision thresholds, and saves
all models + a comprehensive `models/report.json` for the web UI and API.
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd

from clean_data import MedianImputer, analyze_raw_data
from models_ml import (
    DiabetesPipelineBundle,
    GradientBoostedModel,
    LogisticRegressionModel,
    RandomForestModel,
)
from pipeline_utils import (
    BASELINE_MODEL_PATH,
    BEST_MODEL_PATH,
    DEFAULT_THRESHOLD,
    FEATURE_METADATA,
    FEATURE_ORDER,
    MODELS_DIR,
    RAW_DATA_PATH,
    REPORT_PATH,
    TARGET,
    classification_metrics,
    precision_recall_curve_points,
    print_report,
    roc_auc_score,
    roc_curve_points,
    stratified_kfold_indices,
    train_test_split,
)


def _model_builders() -> list[tuple[str, str, callable]]:
    """Return (key, display_name, factory) for the three compared models."""
    return [
        (
            "logistic_regression",
            "Logistic Regression (Linear Baseline)",
            lambda: LogisticRegressionModel(lr=0.08, n_iter=2500, l2=5e-3, class_weight_balanced=True),
        ),
        (
            "random_forest",
            "Random Forest (Bagged Trees)",
            lambda: RandomForestModel(n_estimators=90, max_depth=5, min_samples_leaf=8, random_state=42),
        ),
        (
            "gradient_boosting",
            "Gradient Boosted Trees (XGBoost-style)",
            lambda: GradientBoostedModel(
                n_estimators=90,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=10,
                subsample=0.85,
                l2_reg=4.0,
                random_state=42,
            ),
        ),
    ]


def _threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray) -> list[dict]:
    """Evaluate classification trade-offs across thresholds 0.20..0.70."""
    rows = []
    for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        m = classification_metrics(y_true, y_prob, threshold=t)
        rows.append({
            "threshold": round(t, 2),
            "accuracy": round(m["accuracy"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "specificity": round(m["specificity"], 4),
            "f1": round(m["f1"], 4),
            "tp": m["tp"],
            "fp": m["fp"],
            "tn": m["tn"],
            "fn": m["fn"],
        })
    return rows


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_pts: int = 80) -> list[list[float]]:
    if len(x) <= max_pts:
        return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(x, y)]
    idx = np.linspace(0, len(x) - 1, max_pts, dtype=int)
    return [[round(float(x[i]), 4), round(float(y[i]), 4)] for i in idx]


def train_and_evaluate() -> dict:
    """Run full leak-free training, CV, test evaluation, and save report.json."""
    raw_df = pd.read_csv(RAW_DATA_PATH)
    audit = analyze_raw_data(raw_df)

    X_raw = raw_df[FEATURE_ORDER].copy()
    y = raw_df[TARGET].copy()

    # Stratified 80 / 20 split BEFORE fitting imputer (zero data leakage)
    x_train_raw, x_test_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=42)

    train_imputer = MedianImputer().fit(x_train_raw)
    x_train = train_imputer.transform(x_train_raw)
    x_test = train_imputer.transform(x_test_raw)

    feature_medians = {col: float(x_train[col].median()) for col in FEATURE_ORDER}

    print(
        f"\nStratified Split -> Train: {len(x_train)} patients "
        f"({int((y_train == 1).sum())} diabetic, {int((y_train == 0).sum())} non-diabetic) | "
        f"Test (Unseen): {len(x_test)} patients "
        f"({int((y_test == 1).sum())} diabetic, {int((y_test == 0).sum())} non-diabetic)"
    )

    models_report = {}
    trained_objects = {}
    y_train_arr = y_train.to_numpy(dtype=int)
    y_test_arr = y_test.to_numpy(dtype=int)

    for key, display_name, builder in _model_builders():
        t0 = time.perf_counter()

        # --- 5-Fold Stratified Cross-Validation on Training Set (leak-free inside each fold) ---
        fold_aucs, fold_recalls, fold_f1s = [], [], []
        for tr_idx, val_idx in stratified_kfold_indices(y_train, n_splits=5, random_state=42):
            fold_imp = MedianImputer().fit(x_train_raw.iloc[tr_idx])
            x_tr_f = fold_imp.transform(x_train_raw.iloc[tr_idx])
            x_va_f = fold_imp.transform(x_train_raw.iloc[val_idx])
            m_fold = builder().fit(x_tr_f, y_train_arr[tr_idx], feature_names=FEATURE_ORDER)
            p_va = m_fold.predict_proba(x_va_f)[:, 1]
            fold_aucs.append(roc_auc_score(y_train_arr[val_idx], p_va))
            fm = classification_metrics(y_train_arr[val_idx], p_va, threshold=DEFAULT_THRESHOLD)
            fold_recalls.append(fm["recall"])
            fold_f1s.append(fm["f1"])

        # --- Final Fit on Full 80% Training Set ---
        model = builder().fit(x_train, y_train_arr, feature_names=FEATURE_ORDER)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        p_train = model.predict_proba(x_train)[:, 1]
        p_test = model.predict_proba(x_test)[:, 1]

        train_m = classification_metrics(y_train_arr, p_train, threshold=DEFAULT_THRESHOLD)
        test_m = print_report(display_name, y_test_arr, p_test, DEFAULT_THRESHOLD)
        print(
            f"5-Fold CV ROC-AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f} | "
            f"Train ROC-AUC: {train_m['roc_auc']:.4f} | Fit+CV time: {elapsed_ms} ms"
        )

        fpr, tpr, _ = roc_curve_points(y_test_arr, p_test)
        prec_c, rec_c, pr_auc = precision_recall_curve_points(y_test_arr, p_test)

        imp_arr = model.feature_importances()
        feat_imp = {f: round(float(v), 4) for f, v in zip(FEATURE_ORDER, imp_arr)}

        models_report[key] = {
            "key": key,
            "name": display_name,
            "cv_roc_auc_mean": round(float(np.mean(fold_aucs)), 4),
            "cv_roc_auc_std": round(float(np.std(fold_aucs)), 4),
            "cv_fold_aucs": [round(float(a), 4) for a in fold_aucs],
            "cv_recall_mean": round(float(np.mean(fold_recalls)), 4),
            "cv_f1_mean": round(float(np.mean(fold_f1s)), 4),
            "train_metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in train_m.items()},
            "test_metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in test_m.items()},
            "pr_auc": round(pr_auc, 4),
            "overfitting_gap_auc": round(train_m["roc_auc"] - test_m["roc_auc"], 4),
            "roc_curve": _downsample_curve(fpr, tpr),
            "pr_curve": _downsample_curve(rec_c, prec_c),
            "feature_importance": feat_imp,
            "threshold_sweep": _threshold_sweep(y_test_arr, p_test),
            "test_probabilities": [round(float(p), 4) for p in p_test],
            "elapsed_ms": elapsed_ms,
        }
        trained_objects[key] = model

    # Select winning model primarily by 5-Fold CV ROC-AUC (with Test ROC-AUC tie-break)
    best_key = max(
        models_report.keys(),
        key=lambda k: (models_report[k]["cv_roc_auc_mean"], models_report[k]["test_metrics"]["roc_auc"]),
    )
    best_model = trained_objects[best_key]
    best_name = models_report[best_key]["name"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_bundle = DiabetesPipelineBundle(
        imputer=train_imputer,
        model=best_model,
        model_name=best_name,
        threshold=DEFAULT_THRESHOLD,
        feature_names=FEATURE_ORDER,
        feature_medians=feature_medians,
    )
    joblib.dump(best_bundle, BEST_MODEL_PATH)

    # Save baseline bundle separately as well
    baseline_bundle = DiabetesPipelineBundle(
        imputer=train_imputer,
        model=trained_objects["logistic_regression"],
        model_name=models_report["logistic_regression"]["name"],
        threshold=DEFAULT_THRESHOLD,
        feature_names=FEATURE_ORDER,
        feature_medians=feature_medians,
    )
    joblib.dump(baseline_bundle, BASELINE_MODEL_PATH)

    # Also save secondary models in a single comparison bundle for instant multi-model UI predictions
    all_bundles = {
        k: DiabetesPipelineBundle(
            imputer=train_imputer,
            model=trained_objects[k],
            model_name=models_report[k]["name"],
            threshold=DEFAULT_THRESHOLD,
            feature_names=FEATURE_ORDER,
            feature_medians=feature_medians,
        )
        for k in trained_objects
    }
    joblib.dump(all_bundles, MODELS_DIR / "all_models.pkl")

    report = {
        "project": "Diabetes Risk Screening (Pima Indians Clinical Dataset)",
        "dataset": audit,
        "split": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "train_pct": 80,
            "test_pct": 20,
            "train_positive": int((y_train_arr == 1).sum()),
            "train_negative": int((y_train_arr == 0).sum()),
            "test_positive": int((y_test_arr == 1).sum()),
            "test_negative": int((y_test_arr == 0).sum()),
            "cv_folds": 5,
            "random_state": 42,
        },
        "default_threshold": DEFAULT_THRESHOLD,
        "best_model_key": best_key,
        "best_model_name": best_name,
        "feature_order": FEATURE_ORDER,
        "feature_metadata": FEATURE_METADATA,
        "train_medians": {k: round(v, 3) for k, v in feature_medians.items()},
        "test_y_true": [int(v) for v in y_test_arr],
        "models": models_report,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nWinning Model : {best_name} (CV ROC-AUC={models_report[best_key]['cv_roc_auc_mean']:.4f}, Test ROC-AUC={models_report[best_key]['test_metrics']['roc_auc']:.4f})")
    print(f"Saved bundle  -> {BEST_MODEL_PATH}")
    print(f"Saved report  -> {REPORT_PATH}")
    return report


if __name__ == "__main__":
    train_and_evaluate()
