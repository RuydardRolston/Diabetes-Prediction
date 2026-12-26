"""Step 4 — Generate clear, non-analyst-friendly EDA and evaluation charts.

Produces 8 high-clarity PNG figures inside `models/plots/` using headless
matplotlib (`Agg`) so no GUI windows block automation. Every chart includes
direct annotations and reference lines so someone without a statistics
background can immediately understand what it shows.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline_utils import (
    CLEAN_DATA_PATH,
    DEFAULT_THRESHOLD,
    FEATURE_ORDER,
    PLOTS_DIR,
    RAW_DATA_PATH,
    REPORT_PATH,
    TARGET,
)

# Consistent modern light-on-clean-card chart palette for crisp readability
PALETTE = {
    "bg": "#ffffff",
    "grid": "#e2e8f0",
    "text": "#0f172a",
    "muted": "#475569",
    "blue": "#2563eb",
    "teal": "#0d9488",
    "rose": "#e11d48",
    "amber": "#d97706",
    "purple": "#7c3aed",
    "slate": "#64748b",
}


def _style_ax(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(PALETTE["bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors=PALETTE["text"], labelsize=9.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color=PALETTE["grid"], linestyle="--", linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)


def _plot_01_missing_zeros(report: dict) -> None:
    cols = report["dataset"]["columns"]
    names = [c for c in FEATURE_ORDER if cols[c]["zero_count"] > 0]
    counts = [cols[c]["zero_count"] for c in names]
    pcts = [cols[c]["zero_pct"] for c in names]
    colors = [PALETTE["rose"] if cols[c]["treated_as_missing"] else PALETTE["teal"] for c in names]

    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=PALETTE["bg"])
    _style_ax(ax, "x")
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, counts, color=colors, height=0.58, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Number of Zero Values in Raw Dataset (out of 768 patients)", color=PALETTE["text"], fontsize=10)
    ax.set_title("Data Quality Audit: Impossible Zeros Fixed vs Valid Zeros Kept", fontsize=12.5, fontweight="bold", pad=12, color=PALETTE["text"])

    for bar, cnt, pct, c in zip(bars, counts, pcts, names):
        note = "Fixed with median" if cols[c]["treated_as_missing"] else "Valid 0 (kept)"
        ax.text(bar.get_width() + 6, bar.get_y() + bar.get_height() / 2,
                f"{cnt} ({pct}%) — {note}", va="center", fontsize=9, color=PALETTE["text"])

    ax.set_xlim(0, max(counts) * 1.48)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_missing_zeros.png", dpi=140)
    plt.close()


def _plot_02_class_balance(report: dict) -> None:
    cc = report["dataset"]["class_counts"]
    labels = ["No Diabetes\n(Outcome = 0)", "Diabetes\n(Outcome = 1)"]
    counts = [cc["negative"], cc["positive"]]
    pcts = [cc["negative_pct"], cc["positive_pct"]]

    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor=PALETTE["bg"])
    _style_ax(ax, "y")
    bars = ax.bar(labels, counts, color=[PALETTE["teal"], PALETTE["rose"]], width=0.46)
    ax.set_ylabel("Number of Patients", color=PALETTE["text"], fontsize=10)
    ax.set_title("Target Balance: 65% Non-Diabetic vs 35% Diabetic Patients", fontsize=12.5, fontweight="bold", pad=12, color=PALETTE["text"])
    ax.set_ylim(0, max(counts) * 1.22)

    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 14,
                f"{cnt} patients\n({pct}%)", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=PALETTE["text"])

    ax.annotate(
        "Imbalance Note: Because fewer patients have diabetes,\nmodels use class weighting so diabetic cases aren't ignored.",
        xy=(1, counts[1]), xytext=(0.45, max(counts) * 0.92),
        fontsize=8.8, color=PALETTE["muted"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fff1f2", edgecolor="#fecdd3"),
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_class_balance.png", dpi=140)
    plt.close()


def _plot_03_correlation_heatmap(df_clean: pd.DataFrame) -> None:
    corr = df_clean.corr(numeric_only=True)
    cols = list(corr.columns)
    mat = corr.to_numpy()

    fig, ax = plt.subplots(figsize=(8.6, 6.8), facecolor=PALETTE["bg"])
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    short = [c.replace("DiabetesPedigreeFunction", "Pedigree") for c in cols]
    ax.set_xticklabels(short, rotation=35, ha="right", fontsize=9.5, color=PALETTE["text"])
    ax.set_yticklabels(short, fontsize=9.5, color=PALETTE["text"])
    ax.set_title("Correlation Map: How Measurements Relate to Diabetes (Outcome)", fontsize=12, fontweight="bold", pad=12, color=PALETTE["text"])

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = mat[i, j]
            txt_color = "#ffffff" if abs(val) > 0.52 else PALETTE["text"]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.5, color=txt_color, fontweight="bold" if i == len(cols) - 1 or j == len(cols) - 1 else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Correlation (-1 = opposite, 0 = unrelated, +1 = move together)", fontsize=8.5, color=PALETTE["muted"])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_correlation_heatmap.png", dpi=140)
    plt.close()


def _plot_04_feature_distributions(df_clean: pd.DataFrame) -> None:
    top_feats = [
        ("Glucose", "Plasma Glucose (mg/dL)", 140.0, "140 mg/dL (2h clinical cutoff)"),
        ("BMI", "Body Mass Index (kg/m²)", 30.0, "30 kg/m² (obesity threshold)"),
        ("Age", "Patient Age (years)", None, None),
        ("Insulin", "2-Hour Serum Insulin (µU/mL)", None, None),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), facecolor=PALETTE["bg"])
    neg = df_clean[df_clean[TARGET] == 0]
    pos = df_clean[df_clean[TARGET] == 1]

    for ax, (col, label, ref_val, ref_label) in zip(axes.ravel(), top_feats):
        _style_ax(ax, "y")
        lo = min(df_clean[col].quantile(0.01), df_clean[col].min())
        hi = df_clean[col].quantile(0.98)
        bins = np.linspace(lo, hi, 22)
        ax.hist(neg[col], bins=bins, density=True, alpha=0.55, color=PALETTE["teal"], label=f"No Diabetes (med={neg[col].median():.0f})")
        ax.hist(pos[col], bins=bins, density=True, alpha=0.55, color=PALETTE["rose"], label=f"Diabetes (med={pos[col].median():.0f})")
        if ref_val is not None:
            ax.axvline(ref_val, color=PALETTE["amber"], linestyle="--", linewidth=1.6, label=ref_label)
        ax.set_title(label, fontsize=10.5, fontweight="bold", color=PALETTE["text"])
        ax.set_ylabel("Patient Density", fontsize=8.5, color=PALETTE["muted"])
        ax.legend(fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.suptitle("Healthy vs Diabetic Patients: Key Clinical Measurements", fontsize=13, fontweight="bold", color=PALETTE["text"], y=0.99)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_feature_distributions.png", dpi=140)
    plt.close()


def _plot_05_model_comparison(report: dict) -> None:
    models = report["models"]
    keys = ["logistic_regression", "random_forest", "gradient_boosting"]
    names = ["Logistic\nRegression", "Random\nForest", "Gradient\nBoosted Trees"]
    metrics_spec = [
        ("CV ROC-AUC", lambda m: m["cv_roc_auc_mean"], PALETTE["blue"]),
        ("Test ROC-AUC", lambda m: m["test_metrics"]["roc_auc"], PALETTE["teal"]),
        ("Recall (Sensitivity)", lambda m: m["test_metrics"]["recall"], PALETTE["rose"]),
        ("Precision", lambda m: m["test_metrics"]["precision"], PALETTE["amber"]),
        ("F1 Score", lambda m: m["test_metrics"]["f1"], PALETTE["purple"]),
    ]

    x = np.arange(len(names))
    w = 0.15
    fig, ax = plt.subplots(figsize=(10, 5.0), facecolor=PALETTE["bg"])
    _style_ax(ax, "y")

    for i, (label, getter, color) in enumerate(metrics_spec):
        vals = [getter(models[k]) for k in keys]
        offset = (i - (len(metrics_spec) - 1) / 2) * w
        bars = ax.bar(x + offset, vals, width=w, label=label, color=color)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, color=PALETTE["text"])

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (0.0 to 1.0 — higher is better)", fontsize=9.5, color=PALETTE["text"])
    ax.set_title(f"Model Benchmark on Unseen Patients (Winner: {report['best_model_name']})", fontsize=12, fontweight="bold", pad=12, color=PALETTE["text"])
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=8.8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_model_comparison.png", dpi=140, bbox_inches="tight")
    plt.close()


def _plot_06_roc_and_pr_curves(report: dict) -> None:
    models = report["models"]
    styles = [
        ("logistic_regression", "Logistic Regression", PALETTE["blue"], "--"),
        ("random_forest", "Random Forest", PALETTE["teal"], "-."),
        ("gradient_boosting", "Gradient Boosted Trees", PALETTE["rose"], "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.6), facecolor=PALETTE["bg"])

    _style_ax(ax1, "both")
    ax1.plot([0, 1], [0, 1], linestyle=":", color=PALETTE["slate"], linewidth=1.3, label="Random coin flip (AUC = 0.50)")
    for key, label, color, ls in styles:
        pts = np.array(models[key]["roc_curve"])
        auc = models[key]["test_metrics"]["roc_auc"]
        ax1.plot(pts[:, 0], pts[:, 1], color=color, linestyle=ls, linewidth=2.2, label=f"{label} (AUC = {auc:.3f})")
    ax1.set_xlabel("False Alarm Rate (1 - Specificity)", fontsize=9.5)
    ax1.set_ylabel("Diabetic Cases Caught (Recall / TPR)", fontsize=9.5)
    ax1.set_title("ROC Curve (Closer to Top-Left = Better)", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="#ffffff")

    _style_ax(ax2, "both")
    base_rate = report["split"]["test_positive"] / report["split"]["test_rows"]
    ax2.axhline(base_rate, linestyle=":", color=PALETTE["slate"], linewidth=1.3, label=f"Random baseline ({base_rate:.2f})")
    for key, label, color, ls in styles:
        pts = np.array(models[key]["pr_curve"])
        ap = models[key]["pr_auc"]
        ax2.plot(pts[:, 0], pts[:, 1], color=color, linestyle=ls, linewidth=2.2, label=f"{label} (PR-AUC = {ap:.3f})")
    ax2.set_xlabel("Recall (Share of Diabetic Cases Caught)", fontsize=9.5)
    ax2.set_ylabel("Precision (Share of Alerts That Are True)", fontsize=9.5)
    ax2.set_title("Precision-Recall Curve (Higher = Better)", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#ffffff")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "06_roc_and_pr_curves.png", dpi=140)
    plt.close()


def _plot_07_confusion_and_threshold(report: dict) -> None:
    best = report["models"][report["best_model_key"]]
    tm = best["test_metrics"]
    cm = np.array([[tm["tn"], tm["fp"]], [tm["fn"], tm["tp"]]])
    labels_text = [
        [f"Correctly Cleared\n(True Negative)\n{tm['tn']} patients", f"False Alarm\n(False Positive)\n{tm['fp']} patients"],
        [f"Missed Case\n(False Negative)\n{tm['fn']} patients", f"Correctly Flagged\n(True Positive)\n{tm['tp']} patients"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6), facecolor=PALETTE["bg"])

    ax1.imshow([[0, 1], [1, 0]], cmap="RdYlGn_r", alpha=0.22)
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Predicted: Healthy", "Predicted: Diabetic"], fontsize=9.5, fontweight="bold")
    ax1.set_yticklabels(["Actual: Healthy", "Actual: Diabetic"], fontsize=9.5, fontweight="bold")
    ax1.set_title(f"Confusion Matrix at {DEFAULT_THRESHOLD:.0%} Cutoff\n({report['split']['test_rows']} Unseen Test Patients)", fontsize=10.5, fontweight="bold")
    for i in range(2):
        for j in range(2):
            color = "#065f46" if i == j else "#9f1239"
            ax1.text(j, i, labels_text[i][j], ha="center", va="center", fontsize=9.5, fontweight="bold", color=color)

    _style_ax(ax2, "both")
    sweep = best["threshold_sweep"]
    th = [r["threshold"] for r in sweep]
    rec = [r["recall"] for r in sweep]
    prec = [r["precision"] for r in sweep]
    f1 = [r["f1"] for r in sweep]

    ax2.plot(th, rec, marker="o", color=PALETTE["rose"], linewidth=2.2, label="Recall (cases caught)")
    ax2.plot(th, prec, marker="s", color=PALETTE["blue"], linewidth=2.2, label="Precision (alert accuracy)")
    ax2.plot(th, f1, marker="^", color=PALETTE["teal"], linewidth=2.0, linestyle="--", label="F1 (balance)")
    ax2.axvline(DEFAULT_THRESHOLD, color=PALETTE["amber"], linestyle="--", linewidth=1.8, label=f"Chosen cutoff ({DEFAULT_THRESHOLD:.2f})")
    ax2.set_xlabel("Decision Threshold (Risk Cutoff)", fontsize=9.5)
    ax2.set_ylabel("Score (0.0 – 1.0)", fontsize=9.5)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Why Cutoff = 0.40? Screening Trade-off", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#ffffff")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "07_confusion_matrix_threshold.png", dpi=140)
    plt.close()


def _plot_08_feature_importance(report: dict, df_clean: pd.DataFrame) -> None:
    best = report["models"][report["best_model_key"]]
    imp = best["feature_importance"]
    corrs = df_clean.corr(numeric_only=True)[TARGET]

    feats = sorted(FEATURE_ORDER, key=lambda f: imp[f])
    vals = [imp[f] * 100.0 for f in feats]
    colors = [PALETTE["rose"] if corrs[f] > 0 else PALETTE["teal"] for f in feats]

    fig, ax = plt.subplots(figsize=(9.2, 4.9), facecolor=PALETTE["bg"])
    _style_ax(ax, "x")
    y_pos = np.arange(len(feats))
    bars = ax.barh(y_pos, vals, color=colors, height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feats, fontsize=10, fontweight="bold")
    ax.set_xlabel("Relative Importance in Winning Model (%)", fontsize=10, color=PALETTE["text"])
    ax.set_title(f"What Drives Predictions? ({report['best_model_name']})", fontsize=12, fontweight="bold", pad=12, color=PALETTE["text"])

    for bar, v, f in zip(bars, vals, feats):
        r_val = float(corrs[f])
        direction = "higher -> higher risk" if r_val > 0 else "lower -> higher risk"
        ax.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%  (corr {r_val:+.2f}, {direction})", va="center", fontsize=8.6, color=PALETTE["text"])

    ax.set_xlim(0, max(vals) * 1.48)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "08_feature_importance.png", dpi=140)
    plt.close()


def generate_all_plots(report: dict | None = None) -> list[str]:
    """Generate all 8 EDA + evaluation charts into models/plots/."""
    if report is None:
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            report = json.load(f)

    if not CLEAN_DATA_PATH.exists():
        from clean_data import clean_data
        df_clean, _ = clean_data()
    else:
        df_clean = pd.read_csv(CLEAN_DATA_PATH)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _plot_01_missing_zeros(report)
    _plot_02_class_balance(report)
    _plot_03_correlation_heatmap(df_clean)
    _plot_04_feature_distributions(df_clean)
    _plot_05_model_comparison(report)
    _plot_06_roc_and_pr_curves(report)
    _plot_07_confusion_and_threshold(report)
    _plot_08_feature_importance(report, df_clean)

    files = sorted(p.name for p in PLOTS_DIR.glob("*.png"))
    print(f"Generated {len(files)} explained charts -> {PLOTS_DIR}")
    return files


if __name__ == "__main__":
    generate_all_plots()
