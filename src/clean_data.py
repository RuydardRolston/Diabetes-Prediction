"""Step 1 — Dataset inspection and leak-free preprocessing.

Identifies biologically impossible zeros in clinical measurements, records a
detailed preprocessing audit, and creates a cleaned dataset for visualization
while also providing a train-only MedianImputer for leak-free model training.
"""

import numpy as np
import pandas as pd

from pipeline_utils import CLEAN_DATA_PATH, FEATURE_ORDER, INVALID_ZERO_COLS, RAW_DATA_PATH, TARGET


class MedianImputer:
    """Replaces invalid zeros (and NaNs) using medians learned ONLY on training data."""

    def __init__(self, cols: list[str] | None = None):
        self.cols = cols or list(INVALID_ZERO_COLS)
        self.medians_: dict[str, float] = {}

    def fit(self, x: pd.DataFrame) -> "MedianImputer":
        df = x.copy()
        for col in self.cols:
            vals = df[col].replace(0, np.nan).dropna()
            self.medians_[col] = float(vals.median())
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        df = x.copy()
        for col in self.cols:
            s = df[col].astype(float)
            mask = (s == 0) | s.isna()
            s.loc[mask] = self.medians_[col]
            df[col] = s
        return df

    def fit_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        return self.fit(x).transform(x)


def analyze_raw_data(df: pd.DataFrame) -> dict:
    """Compute a plain-English preprocessing audit of the raw dataset."""
    n_rows, n_cols = df.shape
    missing_zeros = {}
    for col in FEATURE_ORDER:
        zeros = int((df[col] == 0).sum())
        is_invalid = col in INVALID_ZERO_COLS
        non_zero = df.loc[df[col] != 0, col] if is_invalid else df[col]
        missing_zeros[col] = {
            "zero_count": zeros,
            "zero_pct": round(100.0 * zeros / n_rows, 1),
            "treated_as_missing": is_invalid,
            "imputed_median": round(float(non_zero.median()), 2),
            "raw_min": round(float(df[col].min()), 3),
            "clean_min": round(float(non_zero.min()), 3),
            "max": round(float(df[col].max()), 3),
            "mean_clean": round(float(non_zero.mean()), 2),
        }

    neg_count = int((df[TARGET] == 0).sum())
    pos_count = int((df[TARGET] == 1).sum())
    return {
        "n_rows": int(n_rows),
        "n_features": len(FEATURE_ORDER),
        "total_invalid_zeros": sum(
            missing_zeros[c]["zero_count"] for c in INVALID_ZERO_COLS
        ),
        "class_counts": {
            "negative": neg_count,
            "positive": pos_count,
            "negative_pct": round(100.0 * neg_count / n_rows, 1),
            "positive_pct": round(100.0 * pos_count / n_rows, 1),
        },
        "columns": missing_zeros,
    }


def clean_data() -> tuple[pd.DataFrame, dict]:
    """Load raw data, audit invalid zeros, save cleaned CSV for EDA, and return audit."""
    df = pd.read_csv(RAW_DATA_PATH)
    audit = analyze_raw_data(df)
    print(f"Loaded {len(df)} rows from {RAW_DATA_PATH.name}")
    print(f"Found {audit['total_invalid_zeros']} biologically impossible zeros across {len(INVALID_ZERO_COLS)} clinical columns:")
    for col in INVALID_ZERO_COLS:
        info = audit["columns"][col]
        print(f"  - {col:<15}: {info['zero_count']:>3} zeros ({info['zero_pct']:>4.1f}%) -> median {info['imputed_median']}")

    imputer = MedianImputer()
    df_clean = df.copy()
    df_clean[FEATURE_ORDER] = imputer.fit_transform(df[FEATURE_ORDER])

    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"Cleaned dataset saved -> {CLEAN_DATA_PATH}")
    return df_clean, audit


if __name__ == "__main__":
    clean_data()
