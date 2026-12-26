"""Shared paths, feature metadata, splitting, and evaluation utilities."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "diabetes.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "clean" / "diabetes_clean.csv"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = MODELS_DIR / "plots"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
XGB_MODEL_PATH = MODELS_DIR / "xgb_model.pkl"  # kept for backward compatibility
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_model.pkl"
REPORT_PATH = MODELS_DIR / "report.json"

TARGET = "Outcome"
INVALID_ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
DEFAULT_THRESHOLD = 0.40

FEATURE_ORDER = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

FEATURE_METADATA = {
    "Pregnancies": {
        "label": "Pregnancies",
        "unit": "count",
        "kind": "int",
        "min": 0,
        "max": 20,
        "default": 2,
        "normal_range": "0 – 4 (varies by patient)",
        "plain_desc": "Number of times the patient has been pregnant.",
        "clinical_note": "More pregnancies can correlate with higher lifetime gestational diabetes risk.",
    },
    "Glucose": {
        "label": "Plasma Glucose (2h OGTT)",
        "unit": "mg/dL",
        "kind": "float",
        "min": 40,
        "max": 300,
        "default": 115,
        "normal_range": "Normal < 140 mg/dL (fasting < 100)",
        "plain_desc": "Blood sugar concentration 2 hours after an oral glucose tolerance test.",
        "clinical_note": "Strongest single indicator of diabetes: higher glucose signals impaired insulin response.",
    },
    "BloodPressure": {
        "label": "Diastolic Blood Pressure",
        "unit": "mm Hg",
        "kind": "float",
        "min": 20,
        "max": 180,
        "default": 72,
        "normal_range": "Normal < 80 mm Hg",
        "plain_desc": "Pressure in the arteries when the heart rests between beats.",
        "clinical_note": "Elevated blood pressure often co-occurs with insulin resistance and metabolic syndrome.",
    },
    "SkinThickness": {
        "label": "Triceps Skinfold Thickness",
        "unit": "mm",
        "kind": "float",
        "min": 5,
        "max": 100,
        "default": 28,
        "normal_range": "Typical 10 – 40 mm",
        "plain_desc": "Thickness of a skin fold on the back of the upper arm (estimates body fat).",
        "clinical_note": "Reflects subcutaneous fat distribution linked to metabolic risk.",
    },
    "Insulin": {
        "label": "2-Hour Serum Insulin",
        "unit": "µU/mL",
        "kind": "float",
        "min": 10,
        "max": 900,
        "default": 120,
        "normal_range": "Typical fasting 16 – 166 µU/mL",
        "plain_desc": "Amount of insulin hormone in blood 2 hours after glucose intake.",
        "clinical_note": "Very high insulin can mean the body is overproducing insulin to overcome resistance.",
    },
    "BMI": {
        "label": "Body Mass Index (BMI)",
        "unit": "kg/m²",
        "kind": "float",
        "min": 12,
        "max": 70,
        "default": 28.5,
        "normal_range": "Healthy 18.5 – 24.9 kg/m²",
        "plain_desc": "Weight-to-height ratio used to screen for underweight, healthy weight, or obesity.",
        "clinical_note": "Higher BMI is strongly linked with insulin resistance and Type 2 diabetes.",
    },
    "DiabetesPedigreeFunction": {
        "label": "Diabetes Pedigree Score",
        "unit": "score",
        "kind": "float",
        "min": 0.05,
        "max": 2.5,
        "default": 0.42,
        "normal_range": "Low < 0.50 (higher = stronger family history)",
        "plain_desc": "Genetic risk score based on how many relatives have diabetes and their ages.",
        "clinical_note": "Captures inherited predisposition even before lifestyle symptoms appear.",
    },
    "Age": {
        "label": "Age",
        "unit": "years",
        "kind": "int",
        "min": 18,
        "max": 100,
        "default": 33,
        "normal_range": "Adult screening 21 – 81 years",
        "plain_desc": "Patient's age in years.",
        "clinical_note": "Diabetes risk increases steadily with age as insulin sensitivity gradually declines.",
    },
}


def load_clean_data(path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned dataset."""
    return pd.read_csv(path)


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into features X and target y."""
    return df[FEATURE_ORDER].copy(), df[TARGET].copy()


def train_test_split(
    x: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Stratified train/test split using pure NumPy (no Cython/sklearn DLLs)."""
    rng = np.random.default_rng(random_state)
    x, y = x.reset_index(drop=True), y.reset_index(drop=True)

    train_idx, test_idx = [], []
    for label in sorted(y.unique()):
        idx = np.flatnonzero(y.to_numpy() == label)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])

    train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)
    return x.iloc[train_idx].reset_index(drop=True), x.iloc[test_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)


def stratified_kfold_indices(y: pd.Series, n_splits: int = 5, random_state: int = 42):
    """Yield (train_idx, val_idx) for Stratified K-Fold CV using pure NumPy."""
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y)
    folds = [[] for _ in range(n_splits)]

    for label in sorted(np.unique(y_arr)):
        idx = np.flatnonzero(y_arr == label)
        rng.shuffle(idx)
        for i, item in enumerate(idx):
            folds[i % n_splits].append(int(item))

    all_idx = np.arange(len(y_arr))
    for k in range(n_splits):
        val_idx = np.sort(np.array(folds[k], dtype=int))
        train_idx = np.setdiff1d(all_idx, val_idx)
        yield train_idx, val_idx


# ---------------------------------------------------------------- metrics --

def roc_auc_score(y_true, y_score) -> float:
    """ROC-AUC via Mann-Whitney U rank statistic."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    if not len(pos) or not len(neg):
        return float("nan")

    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    for v in np.unique(y_score):
        mask = y_score == v
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    return float(
        (ranks[y_true == 1].sum() - len(pos) * (len(pos) + 1) / 2)
        / (len(pos) * len(neg))
    )


def roc_curve_points(y_true, y_score) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute FPR, TPR, and thresholds for ROC curve."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    scores_sorted = y_score[order]

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    total_pos = max(int((y_true == 1).sum()), 1)
    total_neg = max(int((y_true == 0).sum()), 1)

    fpr = np.concatenate([[0.0], fps / total_neg])
    tpr = np.concatenate([[0.0], tps / total_pos])
    thresholds = np.concatenate([[1.0], scores_sorted])
    return fpr, tpr, thresholds


def precision_recall_curve_points(y_true, y_score) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Precision, Recall, and Average Precision (PR-AUC)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    total_pos = max(int((y_true == 1).sum()), 1)

    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / total_pos

    # Step-wise average precision
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = float(np.sum((recall - recall_prev) * precision))

    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])
    return precision, recall, ap


def classification_metrics(y_true, y_prob, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Compute full binary classification metrics at a given threshold."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    brier = float(np.mean((y_prob - y_true) ** 2))

    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": roc_auc_score(y_true, y_prob),
        "brier_score": brier,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def print_report(name: str, y_true, y_prob, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Pretty-print an evaluation report and return the metrics dict."""
    m = classification_metrics(y_true, y_prob, threshold)
    print(f"\n=== {name} (threshold={threshold:.2f}) ===")
    print(f"Accuracy   : {m['accuracy']:.4f}")
    print(f"Precision  : {m['precision']:.4f}")
    print(f"Recall     : {m['recall']:.4f}")
    print(f"Specificity: {m['specificity']:.4f}")
    print(f"F1 Score   : {m['f1']:.4f}")
    print(f"ROC-AUC    : {m['roc_auc']:.4f}")
    print(f"Confusion  : TN={m['tn']}  FP={m['fp']}  |  FN={m['fn']}  TP={m['tp']}")
    return m
