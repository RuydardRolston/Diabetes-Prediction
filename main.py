"""Diabetes Risk AI Studio — FastAPI deployment server + Beginner-Friendly Web UI.

Run with:
    python run.py serve
or:
    uvicorn main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline_utils import BEST_MODEL_PATH, DEFAULT_THRESHOLD, MODELS_DIR, PLOTS_DIR, REPORT_PATH  # noqa: E402

WEB_INDEX_PATH = ROOT_DIR / "web" / "index.html"
ALL_MODELS_PATH = MODELS_DIR / "all_models.pkl"

ALLOWED_PLOTS = {
    "01_missing_zeros.png",
    "02_class_balance.png",
    "03_correlation_heatmap.png",
    "04_feature_distributions.png",
    "05_model_comparison.png",
    "06_roc_and_pr_curves.png",
    "07_confusion_matrix_threshold.png",
    "08_feature_importance.png",
}

app = FastAPI(
    title="Diabetes Risk Screening API",
    description=(
        "Production-ready FastAPI service for Diabetes Risk Prediction with leak-free "
        "median imputation, multi-model consensus, and per-patient plain-English explanations."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Load artifacts at startup (gracefully fails with a clear message if pipeline hasn't run)
if not BEST_MODEL_PATH.exists() or not REPORT_PATH.exists():
    raise RuntimeError(
        "Model artifacts missing. Please run `python run.py pipeline` first."
    )

best_bundle = joblib.load(BEST_MODEL_PATH)
all_bundles = joblib.load(ALL_MODELS_PATH) if ALL_MODELS_PATH.exists() else {}
with open(REPORT_PATH, "r", encoding="utf-8") as _f:
    PIPELINE_REPORT = json.load(_f)


class PatientData(BaseModel):
    Pregnancies: int = Field(..., ge=0, le=20, description="Number of times pregnant (0–20)", examples=[2])
    Glucose: float = Field(..., ge=0, le=350, description="2-hour plasma glucose in mg/dL (0 = missing, auto-imputed)", examples=[148])
    BloodPressure: float = Field(..., ge=0, le=220, description="Diastolic blood pressure in mm Hg (0 = missing, auto-imputed)", examples=[72])
    SkinThickness: float = Field(..., ge=0, le=120, description="Triceps skinfold thickness in mm (0 = missing, auto-imputed)", examples=[35])
    Insulin: float = Field(..., ge=0, le=950, description="2-hour serum insulin in µU/mL (0 = missing, auto-imputed)", examples=[125])
    BMI: float = Field(..., ge=0, le=80, description="Body Mass Index in kg/m² (0 = missing, auto-imputed)", examples=[33.6])
    DiabetesPedigreeFunction: float = Field(..., ge=0.05, le=3.0, description="Genetic family-history diabetes score", examples=[0.627])
    Age: int = Field(..., ge=18, le=110, description="Patient age in years", examples=[50])


def _risk_tier(prob: float, threshold: float) -> tuple[str, str]:
    if prob >= max(threshold + 0.15, 0.55):
        return "High Risk", "high"
    if prob >= threshold:
        return "Elevated Risk (Borderline)", "moderate"
    if prob >= threshold - 0.12:
        return "Low-Moderate Risk", "watch"
    return "Low Risk", "low"


def _plain_summary(prob: float, tier: str, threshold: float, drivers: list[dict]) -> str:
    up = [d for d in drivers if d["direction"] == "increases"][:2]
    down = [d for d in drivers if d["direction"] == "decreases"][:1]
    parts = [
        f"Estimated diabetes probability is {prob * 100:.1f}% ({tier}, screening cutoff {threshold * 100:.0f}%)."
    ]
    if up:
        up_txt = " and ".join(f"{d['feature']} ({d['value']})" for d in up)
        parts.append(f"The strongest upward push came from {up_txt}.")
    if down:
        d = down[0]
        parts.append(f"Meanwhile, {d['feature']} ({d['value']}) helped lower the risk estimate.")
    return " ".join(parts)


@app.get("/health", tags=["System"])
def health():
    """Health check for deployment readiness probes."""
    return {
        "status": "ok",
        "model_loaded": best_bundle is not None,
        "active_model": best_bundle.model_name,
        "threshold": best_bundle.threshold,
    }


@app.get("/api/report", tags=["Analytics"])
def get_report():
    """Return preprocessing audit, cross-validation, test metrics, and curves."""
    return PIPELINE_REPORT


@app.post("/predict", tags=["Prediction"])
def predict(data: PatientData):
    """Predict diabetes risk and return plain-English per-patient factor breakdown."""
    row = data.model_dump()
    result = best_bundle.explain_patient(row)
    prob = result["diabetes_probability"]
    threshold = result["threshold"]
    tier, tier_code = _risk_tier(prob, threshold)

    consensus = []
    for key, bundle in all_bundles.items():
        p = float(bundle.predict_proba([row])[0][1])
        consensus.append({
            "key": key,
            "model_name": bundle.model_name,
            "probability": round(p, 4),
            "prediction": int(p >= threshold),
        })

    return {
        "diabetes_probability": prob,
        "prediction": result["prediction"],
        "threshold": threshold,
        "risk_tier": tier,
        "risk_tier_code": tier_code,
        "model_name": best_bundle.model_name,
        "plain_english_summary": _plain_summary(prob, tier, threshold, result["drivers"]),
        "drivers": result["drivers"],
        "model_consensus": consensus,
    }


@app.get("/plots/{name}", include_in_schema=False)
def serve_plot(name: str):
    if name not in ALLOWED_PLOTS:
        raise HTTPException(status_code=404, detail="Plot not found")
    path = PLOTS_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Plot file not generated yet")
    return FileResponse(path, media_type="image/png")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'>"
        "<text y='13' font-size='13'>🩺</text></svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    if not WEB_INDEX_PATH.exists():
        return HTMLResponse("<h1>UI template missing</h1>", status_code=500)
    return HTMLResponse(WEB_INDEX_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
