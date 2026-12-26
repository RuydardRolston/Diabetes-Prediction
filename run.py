"""Diabetes Prediction — single entry point.

One command, everything:

    python run.py              # show status
    python run.py pipeline     # clean data + train & evaluate 3 models + generate charts
    python run.py serve        # start the FastAPI web UI + API (http://127.0.0.1:8000)
    python run.py predict      # predict & explain one patient in the terminal
"""

import sys
from pathlib import Path

import uvicorn

SRC = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC))

from pipeline_utils import (  # noqa: E402
    BASELINE_MODEL_PATH,
    BEST_MODEL_PATH,
    CLEAN_DATA_PATH,
    FEATURE_ORDER,
    PLOTS_DIR,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    REPORT_PATH,
)


def status() -> None:
    """Show which pipeline artifacts exist."""
    plots_ok = PLOTS_DIR.exists() and len(list(PLOTS_DIR.glob("*.png"))) >= 8
    rows = [
        ("Raw dataset", RAW_DATA_PATH, RAW_DATA_PATH.exists()),
        ("Cleaned dataset", CLEAN_DATA_PATH, CLEAN_DATA_PATH.exists()),
        ("Winning model", BEST_MODEL_PATH, BEST_MODEL_PATH.exists()),
        ("Baseline model", BASELINE_MODEL_PATH, BASELINE_MODEL_PATH.exists()),
        ("Evaluation report", REPORT_PATH, REPORT_PATH.exists()),
        ("Explained charts (8)", PLOTS_DIR, plots_ok),
    ]
    print("\nDiabetes Prediction — Pipeline Status\n" + "-" * 48)
    for name, path, exists in rows:
        mark = "OK  " if exists else "MISS"
        print(f"[{mark}] {name:<22} {path.relative_to(PROJECT_ROOT)}")
    print("\nNext steps:")
    if not all(r[2] for r in rows):
        print("  python run.py pipeline   # preprocess, train, evaluate & plot")
    else:
        print("  python run.py serve      # start the FastAPI UI & API\n")


def pipeline() -> None:
    """Run the whole pipeline: preprocess -> train/test/evaluate -> charts."""
    import clean_data
    import eda_and_plots
    import train_models

    print("\n" + "=" * 54 + "\n  STEP 1/3  Dataset Preprocessing & Audit\n" + "=" * 54)
    clean_data.clean_data()

    print("\n" + "=" * 54 + "\n  STEP 2/3  Model Training, 5-Fold CV & Testing\n" + "=" * 54)
    report = train_models.train_and_evaluate()

    print("\n" + "=" * 54 + "\n  STEP 3/3  Generating Explained Graphs (8 PNGs)\n" + "=" * 54)
    eda_and_plots.generate_all_plots(report)
    print("\nPipeline complete! Run `python run.py serve` to launch the UI & API.")


def serve() -> None:
    """Start the FastAPI prediction server + interactive UI."""
    if not BEST_MODEL_PATH.exists() or not REPORT_PATH.exists():
        sys.exit("No trained model/report found. Run `python run.py pipeline` first.")
    print("Starting Diabetes AI Studio on http://127.0.0.1:8000  (Swagger API docs at /docs)")
    uvicorn.run("main:app", host="127.0.0.1", port=8000)


def predict() -> None:
    """Predict and explain one patient from the terminal."""
    import joblib

    if not BEST_MODEL_PATH.exists():
        sys.exit("No trained model found. Run `python run.py pipeline` first.")

    prompts = {
        "Pregnancies": "number of pregnancies (e.g. 2)",
        "Glucose": "plasma glucose mg/dL (e.g. 140)",
        "BloodPressure": "diastolic blood pressure mm Hg (e.g. 80)",
        "SkinThickness": "triceps skin thickness mm (e.g. 30)",
        "Insulin": "2-hour serum insulin mu U/mL (e.g. 100)",
        "BMI": "body mass index kg/m^2 (e.g. 33.5)",
        "DiabetesPedigreeFunction": "diabetes pedigree score (e.g. 0.5)",
        "Age": "age in years (e.g. 45)",
    }
    row = {}
    print("\nEnter patient measurements:\n")
    for feat in FEATURE_ORDER:
        row[feat] = float(input(f"  {prompts[feat]}: "))

    bundle = joblib.load(BEST_MODEL_PATH)
    res = bundle.explain_patient(row)
    verdict = "ELEVATED RISK (Positive Screening)" if res["prediction"] == 1 else "LOW RISK (Negative Screening)"
    print(f"\n  Model      : {bundle.model_name}")
    print(f"  Probability: {res['diabetes_probability']:.1%}  (cutoff {res['threshold']:.0%})")
    print(f"  Verdict    : {verdict}\n  Top Drivers:")
    for d in res["drivers"][:4]:
        arrow = "UP  " if d["direction"] == "increases" else ("DOWN" if d["direction"] == "decreases" else "FLAT")
        print(f"    [{arrow}] {d['feature']:<24} = {d['value']} (median {d['dataset_median']}, {d['impact_share_pct']}% weight)")
    print()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"pipeline": pipeline, "serve": serve, "status": status, "predict": predict}.get(
        cmd, lambda: print(f"Unknown command '{cmd}'. Try: pipeline | serve | status | predict")
    )()
