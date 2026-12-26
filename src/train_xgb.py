"""Step 2 — Train the XGBoost model (the main model)."""

import joblib
from xgboost import XGBClassifier

from pipeline_utils import CLEAN_DATA_PATH, XGB_MODEL_PATH, load_clean_data, print_report, train_test_split, xy

THRESHOLD = 0.40  # decision cutoff: probability >= 0.40 => predict diabetes


def train() -> XGBClassifier:
    """Train, evaluate and save the XGBoost classifier."""
    x_train, x_test, y_train, y_test = train_test_split(*xy(load_clean_data(CLEAN_DATA_PATH)))

    # Compensate for class imbalance (fewer diabetic patients).
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
    )
    model.fit(x_train, y_train)

    y_prob = model.predict_proba(x_test)[:, 1]
    print_report("XGBoost", y_test.to_numpy(), y_prob, THRESHOLD)

    XGB_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, XGB_MODEL_PATH)
    print(f"Model saved -> {XGB_MODEL_PATH}")
    return model


if __name__ == "__main__":
    train()
