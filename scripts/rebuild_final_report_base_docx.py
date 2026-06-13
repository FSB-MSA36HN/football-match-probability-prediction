#!/usr/bin/env python3
"""Rebuild base Final Report docx after corruption (THA-605 recovery)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission" / "Machine Learning Final Report Football Match Prediction.docx"
METRICS = json.loads((ROOT / "output" / "metrics.json").read_text())
CHARTS = ROOT / "output" / "final_report" / "extracted_charts"
PRES = ROOT / "presentation_assets"


def _h(doc: Document, text: str, level: int = 1) -> None:
    doc.add_paragraph(text, style=f"Heading {level}")


def _p(doc: Document, text: str):
    return doc.add_paragraph(text)


def _fig(doc: Document, path: Path, caption: str) -> None:
    pic = doc.add_paragraph()
    pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic.add_run().add_picture(str(path), width=Inches(5.5))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap.runs:
        cap.runs[0].italic = True


def _table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    for j, h in enumerate(headers):
        t.rows[0].cells[j].text = h
    for ri, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            t.rows[ri].cells[j].text = val


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    # Ensure result charts exist (from prior docx extract or presentation export)
    for i, name in enumerate(
        ["image1.png", "image2.png", "image3.png", "image4.png", "image5.png"], start=1
    ):
        dst = CHARTS / name
        if not dst.exists():
            alt = PRES / {
                1: "mae_comparison.png",
                2: "wdl_logloss_comparison.png",
            }.get(i)
            if alt and alt.exists():
                shutil.copy(alt, dst)

    doc = Document()
    _p(doc, "MACHINE LEARNING FINAL PROJECT REPORT").alignment = WD_ALIGN_PARAGRAPH.CENTER
    _p(doc, "Football Match Prediction: Outcomes and Total Goals Analysis").alignment = WD_ALIGN_PARAGRAPH.CENTER
    _p(doc, "Main Task: Total Goals Prediction using Poisson Regression").alignment = WD_ALIGN_PARAGRAPH.CENTER
    _p(doc, "Bonus Advanced Task: Home / Draw / Away Probability Prediction").alignment = WD_ALIGN_PARAGRAPH.CENTER

    _h(doc, "0. Table of Contents")
    _h(doc, "1. Introduction")
    _h(doc, "1.1. Motivation and project overview", 2)
    _p(
        doc,
        "Football match prediction is noisy: outcomes depend on form, home advantage, schedule density, "
        "and randomness. This project builds an end-to-end ML pipeline on 110,938 labeled matches (2019–2021) "
        "to predict total goals (main task) and Home/Draw/Away probabilities (bonus task).",
    )
    _h(doc, "1.2. Project contributions", 2)
    for item in [
        "Poisson regression baseline aligned with count-data nature of total goals.",
        "Leakage-safe time-based validation and mean-encoding on train folds only.",
        "18 hand-crafted historical features focused on scoring rates, not win points.",
        "Bonus LightGBM + CatBoost ensemble for multiclass match-outcome probabilities.",
        "Honest discussion of low R² (~0.05) and weak draw recall (~5.7%).",
    ]:
        _p(doc, f"• {item}")

    _h(doc, "2. Dataset and Problem Definition")
    _h(doc, "2.1. Main dataset for Total Goals Regression", 2)
    _table(
        doc,
        ["Item", "Value"],
        [
            ["Labeled train rows", "110,938"],
            ["Test rows", "72,711"],
            ["Raw columns", "190"],
            ["Target", "total_goals = home_goals + away_goals"],
        ],
    )
    _h(doc, "2.2. Bonus dataset for probability prediction", 2)
    _p(doc, "Same underlying matches; bonus task predicts P(Home), P(Draw), P(Away) with 144,290 W/D/L rows.")
    _h(doc, "2.3. Formal problem definition", 2)
    _table(
        doc,
        ["Task", "Input", "Output", "Primary metric"],
        [
            ["Main", "18 numeric features", "total_goals_pred", "MAE / RMSE / R²"],
            ["Bonus", "369 tabular features", "p_home, p_draw, p_away", "Log-Loss"],
        ],
    )

    _h(doc, "3. Project Process and Methodology")
    _h(doc, "3.1. End-to-end machine learning workflow", 2)
    for step in [
        "Load raw CSV and score/target files.",
        "Parse targets; clean dates and booleans.",
        "Engineer 10-match historical features per team.",
        "Time-based validation (main) and Stratified K-Fold OOF (bonus).",
        "Train models, evaluate, export preds_test.csv and submission CSV.",
    ]:
        _p(doc, step)
    _h(doc, "3.2. Why Poisson Regression for the main task?", 2)
    _p(
        doc,
        "total_goals is non-negative count data. Poisson GLM models log E[y|X], keeping predictions non-negative. "
        "PoissonRegressor runs in a pipeline with StandardScaler(max_iter=2000). Predictions are clipped to "
        f"[0, p99(train)] = [0, {METRICS['pred_clip_upper_p99_train']}] to cap rare blowouts.",
    )
    _p(doc, "E[y | X] = exp(beta_0 + beta_1 x_1 + ... + beta_p x_p)")
    _p(
        doc,
        "In implementation, PoissonRegressor is placed in a pipeline with StandardScaler and "
        "PoissonRegressor(max_iter=2000). Predictions are clipped to [0, the 99th percentile of "
        "total_goals on the train set] to limit overly large outlier predictions.",
    )

    _h(doc, "4. Main Task - Total Goals Regression")
    _h(doc, "4.1. Feature engineering for the main task", 2)
    _p(doc, "18 features from 10-match history × 2 teams; excludes win_rate/draw_rate irrelevant to goal counts.")
    _h(doc, "4.2. Validation strategy", 2)
    _p(doc, "Time-ordered 80/20 split: 88,751 train / 22,187 validation (no shuffle).")
    _h(doc, "4.3. Output design", 2)
    _p(doc, "preds_test.csv with columns id, total_goals_pred.")

    _h(doc, "5. Bonus Advanced Task - Match Outcome Probability")
    _h(doc, "5.1. Why this part is presented as bonus", 2)
    _p(doc, "Advanced multiclass probability task beyond core regression syllabus.")
    _h(doc, "5.2. Bonus feature engineering", 2)
    _p(doc, "369 engineered columns including coach/league IDs and rolling historical stats.")
    _h(doc, "5.3. Bonus models and training strategy", 2)
    _p(doc, "LightGBM + CatBoost with early stopping; ensemble P = α·P_LGBM + (1−α)·P_CatBoost tuned on OOF.")

    _h(doc, "6. Experiments and Results")
    _h(doc, "6.1. Experimental protocol", 2)
    _table(
        doc,
        ["Aspect", "Main task", "Bonus task"],
        [["Split", "Time 80/20", "Stratified 5-fold OOF"], ["Metric", "MAE", "Log-Loss"]],
    )
    _h(doc, "6.2. Main task results - Total Goals Regression", 2)
    _table(
        doc,
        ["Model / Baseline", "MAE", "RMSE", "R²"],
        [
            ["Mean baseline", f"{METRICS['baseline_mae']:.2f}", f"{METRICS['baseline_rmse']:.2f}", "0.00"],
            ["PoissonRegressor", f"{METRICS['poisson_mae']:.2f}", f"{METRICS['poisson_rmse']:.2f}", f"{METRICS['poisson_r2']:.2f}"],
        ],
    )
    if (CHARTS / "image1.png").exists():
        _fig(doc, CHARTS / "image1.png", "Figure 1. MAE comparison between Mean Baseline and PoissonRegressor.")
    _p(doc, f"Poisson MAE {METRICS['poisson_mae']:.2f} beats mean baseline {METRICS['baseline_mae']:.2f}; R² ≈ {METRICS['poisson_r2']:.2f}.")

    _h(doc, "6.3. Bonus results - Log-Loss and probability quality", 2)
    if (CHARTS / "image2.png").exists():
        _fig(doc, CHARTS / "image2.png", "Figure 2. OOF Log-Loss comparison for the bonus probability task.")
    _p(doc, "Final ensemble OOF Log-Loss 1.005 vs Uniform Baseline 1.099 and Train Prior 1.073.")

    _h(doc, "6.4. Bonus results - hard-label accuracy", 2)
    if (CHARTS / "image3.png").exists():
        _fig(
            doc,
            CHARTS / "image3.png",
            "Figure 3. Per-class recall shows that the model is strong on Home, weak on Draw, and moderate on Away.",
        )
    _p(doc, "Accuracy 48.86%; Draw recall ~5.65% when converting probabilities via argmax.")

    _h(doc, "6.5. Bonus prediction distribution", 2)
    if (CHARTS / "image4.png").exists():
        _fig(doc, CHARTS / "image4.png", "Figure 4. Predicted label distribution on OOF train.")
    if (CHARTS / "image5.png").exists():
        _fig(doc, CHARTS / "image5.png", "Figure 5. Predicted label distribution on test set.")
    _p(doc, "Model over-predicts Home and under-predicts Draw.")

    _h(doc, "7. Discussion")
    _h(doc, "7.1. Why the main regression result is reasonable but limited", 2)
    _p(doc, "MAE gain is real but small; football goal counts remain highly stochastic.")
    _h(doc, "7.2. Why probability prediction is a useful bonus", 2)
    _p(doc, "Probability outputs support betting-style evaluation via Log-Loss without forcing a single label.")
    _h(doc, "7.3. Limitations", 2)
    _p(doc, "No external data (injuries, odds); linear Poisson misses nonlinear interactions; draw class imbalance.")

    _h(doc, "8. Conclusions and Future Work")
    _h(doc, "8.1. Completed work", 2)
    _p(doc, "End-to-end pipeline with reproducible metrics in output/metrics.json and notebook solutions.")
    _h(doc, "8.2. Future work", 2)
    _p(doc, "Negative Binomial regression, GBDT for counts, class-weighting for draw, calibration, sequence models.")

    _h(doc, "9. References to Project Files")
    _p(doc, "Báo cáo này được tổng hợp từ hai tài liệu kế hoạch và phân tích implementation do người học cung cấp:")
    _table(
        doc,
        ["Source file", "Role in this report"],
        [
            ["total_goals_linear_regression_plan.md", "Main task design notes."],
            ["probability_time_series_plan.md", "Bonus task design notes."],
        ],
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"OK rebuilt base docx → {OUT} ({len(doc.paragraphs)} paragraphs)")


if __name__ == "__main__":
    main()
