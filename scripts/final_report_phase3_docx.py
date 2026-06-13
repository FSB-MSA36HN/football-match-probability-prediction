#!/usr/bin/env python3
"""
Phase 3 — embed figures/tables and polish Final Report docx (THA-605, THA-611).

Run from repo root:
    python scripts/final_report_phase3_docx.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "submission" / "Machine Learning Final Report Football Match Prediction.docx"
FIG_DIR = ROOT / "output" / "final_report"
BENCHMARK_JSON = FIG_DIR / "running_time_benchmark.json"
BASELINE_JSON = FIG_DIR / "baseline_comparison.json"
POISSON_IMP_JSON = FIG_DIR / "poisson_feature_importance.json"
LGB_IMP_JSON = FIG_DIR / "lgb_feature_importance.json"
ERROR_JSON = FIG_DIR / "error_analysis.json"

SECTION_6_V2_RENUMBER = {
    "6.2. Main task results - Total Goals Regression": "6.5. Main task results - Total Goals Regression",
    "6.3. Bonus results - Log-Loss and probability quality": "6.6. Bonus results - Log-Loss and probability quality",
    "6.4. Bonus results - hard-label accuracy": "6.7. Bonus results - hard-label accuracy",
    "6.5. Bonus prediction distribution": "6.8. Bonus prediction distribution",
    "6.6. Computational Complexity and Running Time": "6.9. Computational Complexity and Running Time",
}
SECTION_6_V2_RENUMBER_REV = {v: k for k, v in SECTION_6_V2_RENUMBER.items()}

POISSON_IMPL_MARKER = (
    "In implementation, PoissonRegressor is placed in a pipeline with StandardScaler "
    "and PoissonRegressor(max_iter=2000). Predictions are clipped to [0, the 99th "
    "percentile of total_goals on the train set] to limit overly large outlier predictions."
)


def _find_paragraph(doc: Document, text: str, *, style_prefix: str | None = None) -> Paragraph:
    for para in doc.paragraphs:
        if para.text.strip() != text.strip():
            continue
        if style_prefix and not para.style.name.startswith(style_prefix):
            continue
        return para
    raise ValueError(f"Paragraph not found: {text!r}")


def _find_paragraph_index(doc: Document, text: str) -> int:
    for i, para in enumerate(doc.paragraphs):
        if para.text.strip() == text.strip():
            return i
    raise ValueError(f"Paragraph not found: {text!r}")


def _insert_after(paragraph: Paragraph) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    return Paragraph(new_p, paragraph._parent)


def _set_para_text(paragraph: Paragraph, text: str, style: str = "Normal") -> Paragraph:
    paragraph.text = text
    try:
        paragraph.style = style
    except KeyError:
        if style == "normal":
            paragraph.style = "Normal"
        else:
            raise
    return paragraph


def _append_para_after(anchor: Paragraph, text: str, style: str = "Normal") -> Paragraph:
    return _set_para_text(_insert_after(anchor), text, style)


def _append_figure_after(anchor: Paragraph, image_name: str, caption: str, width: float = 5.5) -> Paragraph:
    path = FIG_DIR / image_name
    if not path.exists():
        raise FileNotFoundError(path)
    pic_p = _insert_after(anchor)
    pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic_p.add_run().add_picture(str(path), width=Inches(width))
    cap = _insert_after(pic_p)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.text = caption
    if cap.runs:
        cap.runs[0].italic = True
    return cap


def _append_table_after(doc: Document, anchor: Paragraph, headers: list[str], rows: list[list[str]]) -> Paragraph:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    for j, h in enumerate(headers):
        table.rows[0].cells[j].text = h
    for ri, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            table.rows[ri].cells[j].text = val
    anchor._p.addnext(table._tbl)
    # Return a paragraph after the table for continued chaining
    tail = _insert_after(anchor)
    table._tbl.addnext(tail._p)
    return tail


def _remove_body_between(doc: Document, start_after_text: str, end_before_text: str, *, end_style: str | None = None) -> None:
    body = doc.element.body
    removing = False
    for child in list(body):
        if child.tag.endswith("}p"):
            texts = [t.text for t in child.iter(qn("w:t")) if t.text]
            text = "".join(texts).strip()
            if text == start_after_text:
                removing = True
                continue
            if text == end_before_text:
                if end_style is None:
                    break
                p_pr = child.find(qn("w:pPr"))
                style_val = ""
                if p_pr is not None:
                    p_style = p_pr.find(qn("w:pStyle"))
                    if p_style is not None:
                        style_val = p_style.get(qn("w:val"), "")
                if end_style in style_val:
                    break
        if removing:
            body.remove(child)


def _remove_misplaced_front_matter(doc: Document) -> None:
    """Drop orphan blocks between the title block and the TOC heading."""
    body = doc.element.body
    title_end_el = None
    toc_el = None
    for child in body:
        if child.tag.endswith("}p"):
            texts = [t.text for t in child.iter(qn("w:t")) if t.text]
            text = "".join(texts).strip()
            if text.startswith("Bonus Advanced Task:"):
                title_end_el = child
            if text == "0. Table of Contents":
                toc_el = child
                break
    if title_end_el is None or toc_el is None:
        return
    removing = False
    for child in list(body):
        if child is title_end_el:
            removing = True
            continue
        if child is toc_el:
            break
        if removing:
            body.remove(child)


def fix_title_line(doc: Document) -> None:
    p = doc.paragraphs[2]
    if "\n" in p.text and "Poisson Regression" in p.text and "Bonus" in p.text:
        p.text = "Main Task: Total Goals Prediction using Poisson Regression"
        bonus = p.insert_paragraph_before(
            "Bonus Advanced Task: Home / Draw / Away Probability Prediction"
        )
        bonus.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p._p.addnext(bonus._p)


def _rename_heading(doc: Document, old: str, new: str) -> None:
    for para in doc.paragraphs:
        if para.text.strip() == old:
            para.text = new
            return


def renumber_section_6_headings(doc: Document, mapping: dict[str, str]) -> None:
    for old, new in mapping.items():
        if any(p.text.strip() == old for p in doc.paragraphs):
            _rename_heading(doc, old, new)


def _main_task_results_heading(doc: Document) -> str:
    for candidate in (
        "6.5. Main task results - Total Goals Regression",
        "6.2. Main task results - Total Goals Regression",
    ):
        if any(p.text.strip() == candidate for p in doc.paragraphs):
            return candidate
    raise ValueError("Main task results heading not found")


def _bonus_pred_dist_heading(doc: Document) -> str:
    for candidate in (
        "6.8. Bonus prediction distribution",
        "6.5. Bonus prediction distribution",
    ):
        if any(p.text.strip() == candidate for p in doc.paragraphs):
            return candidate
    raise ValueError("Bonus prediction distribution heading not found")


def remove_v2_section_3_pipeline(doc: Document) -> None:
    if not any(p.text.strip() == "3.1.1. End-to-End ML Pipeline" for p in doc.paragraphs):
        return
    _remove_body_between(
        doc,
        "Train models, evaluate, export preds_test.csv and submission CSV.",
        "3.2. Why Poisson Regression for the main task?",
        end_style="Heading2",
    )


def remove_section_6_v2(doc: Document) -> None:
    if not any(p.text.strip() == "6.2. Baseline and Model Comparison" for p in doc.paragraphs):
        return
    _remove_body_between(
        doc,
        "6.1.1. Hyperparameter Selection Rationale",
        _main_task_results_heading(doc),
        end_style="Heading2",
    )


def remove_section_3_extensions(doc: Document) -> None:
    if not any(p.text.strip() == "3.2.1. Data Pre-processing" for p in doc.paragraphs):
        return
    _remove_body_between(
        doc,
        POISSON_IMPL_MARKER,
        "4. Main Task - Total Goals Regression",
        end_style="Heading1",
    )


def _remove_heading_block(doc: Document, heading_text: str, end_before_text: str) -> None:
    body = doc.element.body
    removing = False
    for child in list(body):
        if child.tag.endswith("}p"):
            texts = [t.text for t in child.iter(qn("w:t")) if t.text]
            text = "".join(texts).strip()
            if text == heading_text:
                removing = True
            if removing and text == end_before_text:
                break
        if removing:
            body.remove(child)


def remove_section_6_extensions(doc: Document) -> None:
    remove_section_6_v2(doc)
    renumber_section_6_headings(doc, SECTION_6_V2_RENUMBER_REV)

    main_heading = "6.2. Main task results - Total Goals Regression"
    if any(p.text.strip() == "6.1.1. Hyperparameter Selection Rationale" for p in doc.paragraphs):
        if any(p.text.strip() == main_heading for p in doc.paragraphs):
            _remove_body_between(
                doc,
                "6.1. Experimental protocol",
                main_heading,
                end_style="Heading2",
            )
    comp_headings = (
        "6.6. Computational Complexity and Running Time",
        "6.9. Computational Complexity and Running Time",
    )
    for comp in comp_headings:
        if any(p.text.strip() == comp for p in doc.paragraphs):
            _remove_heading_block(doc, comp, "7. Discussion")


def insert_pipeline_section(doc: Document) -> None:
    if any(p.text.strip() == "3.1.1. End-to-End ML Pipeline" for p in doc.paragraphs):
        return
    anchor = _find_paragraph(doc, "Train models, evaluate, export preds_test.csv and submission CSV.")
    anchor = _append_para_after(anchor, "3.1.1. End-to-End ML Pipeline", "Heading 2")
    anchor = _append_figure_after(
        anchor,
        "ml_pipeline_diagram.png",
        "Figure 1. End-to-end machine learning pipeline for the football match prediction project. "
        "Raw CSV rows pass through shared preprocessing, then branch into the main regression task "
        "(18 features → Poisson GLM → total goals) and the bonus classification task "
        "(369 engineered features → LightGBM + CatBoost ensemble → W/D/L probabilities).",
        width=6.0,
    )
    _append_para_after(
        anchor,
        "The pipeline is deliberately modular and leakage-aware. Both tasks share score parsing, date "
        "normalization, and a rolling 10-match history window, but diverge at feature selection. A "
        "time-ordered 80/20 split simulates forecasting future fixtures; fold-specific statistics are "
        "computed on the training slice only. Having outlined the full workflow, the following "
        "subsections detail each preprocessing decision and its modeling rationale.",
    )


def insert_section_3_extensions(doc: Document) -> None:
    if any(p.text.strip() == "3.2.1. Data Pre-processing" for p in doc.paragraphs):
        return
    anchor = _find_paragraph(doc, POISSON_IMPL_MARKER)

    anchor = _append_para_after(anchor, "3.2.1. Data Pre-processing", "Heading 2")
    anchor = _append_para_after(
        anchor,
        "Before feature engineering, raw CSV rows pass through a fixed cleaning pipeline shared by both the "
        "main regression task and the bonus classification task.",
    )
    anchor = _append_para_after(anchor, "Score parsing and target construction (main task)", "Heading 3")
    anchor = _append_para_after(
        anchor,
        "The regression target total_goals is derived from the score column in train_target_and_scores.csv. "
        "Only strings matching ^\\s*(\\d+)\\s*-\\s*(\\d+)\\s*$ are accepted. This yields 110,938 labeled "
        "main-task rows (output/metrics.json: n_full_train = 110,938).",
    )
    anchor = _append_para_after(anchor, "Date and boolean normalization", "Heading 3")
    anchor = _append_para_after(
        anchor,
        "Dates: match_date and historical match_date columns use pd.to_datetime(..., errors='coerce'). "
        "Booleans: is_cup and is_play_home are coerced to numeric {0, 1}.",
    )
    anchor = _append_para_after(anchor, "Missing-value handling", "Heading 3")
    anchor = _append_table_after(
        doc,
        anchor,
        ["Column / feature", "Missing rate (main train)", "Treatment"],
        [
            ["home_team_history_match_date_1", "1.04%", "home_missing_rest_days flag; rest days imputed"],
            ["away_team_history_match_date_1", "1.11%", "away_missing_rest_days flag; rest days imputed"],
            ["home_team_history_goal_1", "1.04%", "Excluded from rolling means via skipna=True"],
            ["away_team_history_goal_1", "1.11%", "Same as above"],
            ["league_id", "0.00%", "Unseen leagues at inference fall back to global mean"],
            ["home_team_coach_id", "19.58%", "home_coach_missing flag; CatBoost categorical"],
            ["away_team_coach_id", "19.66%", "away_coach_missing flag"],
        ],
    )
    anchor = _append_para_after(anchor, "Rest days imputation (main task)", "Heading 3")
    anchor = _append_para_after(
        anchor,
        "When the most recent historical match date is missing, days_since_last is filled with the median rest "
        "days computed on the training fold only (6.93 days home, 6.94 days away).",
    )
    anchor = _append_para_after(anchor, "Leakage control", "Heading 3")
    anchor = _append_para_after(
        anchor,
        "league_goal_rate uses mean-encoding on the training fold only. The bonus task drops score and target "
        "from feature columns to prevent label leakage.",
    )
    anchor = _append_para_after(anchor, "Prediction post-processing (main task)", "Heading 3")
    anchor = _append_para_after(
        anchor,
        "Poisson predictions are clipped to [0, p99(total_goals on train)]. Upper bound is 8.0 goals "
        "(output/metrics.json: pred_clip_upper_p99_train = 8.0).",
    )
    anchor = _append_para_after(anchor, "Probability post-processing (bonus task)", "Heading 3")
    anchor = _append_para_after(
        anchor,
        "Raw multiclass probabilities undergo NaN→uniform 1/3, epsilon clipping, and row-wise normalization.",
    )

    anchor = _append_para_after(anchor, "3.3. Statistical Data Analysis", "Heading 2")
    anchor = _append_para_after(
        anchor,
        "We analyze the main-task labeled set (110,938 matches, Dec 2019 – May 2021) and the W/D/L distribution. "
        "Descriptive statistics establish the dataset's shape; below we interpret distributional properties and "
        "their modeling consequences.",
    )
    anchor = _append_para_after(anchor, "Dataset overview", "Heading 3")
    anchor = _append_table_after(
        doc,
        anchor,
        ["Statistic", "Value"],
        [
            ["Labeled main-task rows", "110,938"],
            ["Raw CSV columns", "190"],
            ["Date range", "2019-12-01 to 2021-05-01"],
            ["Train / validation (time split, 80/20)", "88,751 / 22,187"],
        ],
    )
    anchor = _append_para_after(anchor, "Target distribution — total goals", "Heading 3")
    anchor = _append_table_after(
        doc,
        anchor,
        ["Statistic", "Value"],
        [
            ["Mean", "2.76"],
            ["Std. dev.", "1.80"],
            ["Median", "3.0"],
            ["Skewness", "0.80 (right-skewed)"],
        ],
    )
    anchor = _append_figure_after(
        anchor,
        "eda_total_goals_histogram.png",
        "Figure 2. Distribution of total goals (main task train set). Unimodal right-skewed count distribution.",
    )
    anchor = _append_para_after(
        anchor,
        "Total goals exhibit right skewness (0.80), mean 2.76, median 3.0. Skewness violates OLS normality "
        "assumptions; Poisson regression is better aligned. The mode at 2 goals coexists with a long tail to 18 — "
        "explaining why R² stays low while MAE remains practical.",
    )
    anchor = _append_para_after(anchor, "Class balance — Home / Draw / Away", "Heading 3")
    anchor = _append_table_after(
        doc,
        anchor,
        ["Outcome", "Count", "Share"],
        [["Home win", "48,113", "43.4%"], ["Draw", "27,651", "24.9%"], ["Away win", "35,174", "31.7%"]],
    )
    anchor = _append_figure_after(
        anchor,
        "eda_hda_distribution.png",
        "Figure 3. Match outcome distribution (Home / Draw / Away). Home advantage visible; draw minority foreshadows bonus recall.",
    )
    anchor = _append_para_after(
        anchor,
        "Home wins (43.4%), draws (24.9%), away wins (31.7%). The draw minority (~1:1.7 vs. home) preconditions "
        "weak draw recall under argmax despite calibrated probabilities.",
    )
    anchor = _append_figure_after(
        anchor,
        "eda_missing_rates.png",
        "Figure 4. Missing-data rates for key columns. Structured missingness in coach IDs vs. sparse history gaps.",
    )
    anchor = _append_para_after(
        anchor,
        "~1% missing on recent history slots vs. ~20% missing coach IDs. We impute rest days (median 6.93 days) "
        "and flag missingness rather than drop rows; coach missingness is handled via explicit flags in the bonus task.",
    )
    anchor = _append_figure_after(
        anchor,
        "eda_matches_by_year.png",
        "Figure 5. Labeled matches by calendar year. 2020 dominance justifies temporal validation.",
    )
    anchor = _append_para_after(
        anchor,
        "64.5% of matches fall in 2020, reflecting COVID calendar compression. Time-based validation tests "
        "generalization to 2021 scheduling patterns more than a uniform temporal mix.",
    )

    anchor = _append_para_after(anchor, "3.4. Dimensionality Reduction Visualization", "Heading 2")
    anchor = _append_para_after(
        anchor,
        "Univariate EDA summarizes marginal distributions; multivariate projections next test whether features "
        "jointly separate outcomes or goal counts.",
    )
    anchor = _append_para_after(anchor, "3.4.1. Principal Component Analysis — Main Task", "Heading 3")
    anchor = _append_table_after(
        doc,
        anchor,
        ["Component", "Explained variance"],
        [["PC1", "17.96%"], ["PC2", "16.33%"], ["PC1 + PC2", "34.30%"]],
    )
    anchor = _append_figure_after(
        anchor,
        "pca_main_task_2d.png",
        "Figure 6. PCA 2D projection of 18 standardized main-task features (n = 15,000), colored by total goals. "
        "PC1 + PC2 explain 34.30% of variance.",
    )
    anchor = _append_para_after(
        anchor,
        "We apply PCA after standardizing all 18 main-task features. PC1 loads on offensive/defensive form and "
        "league_goal_rate; PC2 contrasts rest-day and cup context. Coloring by realized total_goals reveals a weak "
        "monotonic gradient along PC1 but no discrete clusters — consistent with low validation R² (~0.05). PCA "
        "functions as diagnostic evidence rather than a dimensionality-reduction step; we retain all 18 features.",
    )
    anchor = _append_para_after(anchor, "3.4.2. UMAP Embedding — Bonus Task", "Heading 3")
    anchor = _append_figure_after(
        anchor,
        "umap_bonus_task_2d.png",
        "Figure 7. UMAP 2D embedding of 369 bonus-task features (n = 8,000 stratified sample), colored by outcome. "
        "Draw points overlap home and away regions.",
    )
    _append_para_after(
        anchor,
        "UMAP on a stratified 8,000-row sample shows partial home/away separation but extensive draw overlap with "
        "both clusters. This geometry matches ~5.7% draw recall under argmax decoding: draws occupy boundary zones "
        "where home and away manifolds overlap. UMAP is exploratory only and does not enter the production pipeline.",
    )


def insert_section_6_v2(
    doc: Document,
    baseline: dict,
    poisson_imp: dict,
    lgb_imp: dict,
    error: dict,
) -> None:
    if any(p.text.strip() == "6.2. Baseline and Model Comparison" for p in doc.paragraphs):
        return

    main_para = _find_paragraph(doc, _main_task_results_heading(doc))
    anchor = main_para.insert_paragraph_before("6.2. Baseline and Model Comparison")
    anchor.style = "Heading 2"
    anchor = _append_para_after(
        anchor,
        "To justify Poisson regression, we compare three predictors on the same time-based validation split "
        f"({baseline['n_train']:,} train / {baseline['n_valid']:,} valid, 18 features, clipped to [0, 8.0]).",
    )
    models = baseline["models"]
    anchor = _append_table_after(
        doc,
        anchor,
        ["Model", "Description", "MAE ↓", "RMSE ↓", "R² ↑"],
        [
            [
                "Mean baseline",
                "Predict train mean for every match",
                f"{models['mean_baseline']['mae']:.3f}",
                f"{models['mean_baseline']['rmse']:.3f}",
                f"{models['mean_baseline']['r2']:.3f}",
            ],
            [
                "Linear Regression (OLS)",
                "StandardScaler + OLS, clipped",
                f"{models['linear_regression']['mae']:.3f}",
                f"{models['linear_regression']['rmse']:.3f}",
                f"{models['linear_regression']['r2']:.3f}",
            ],
            [
                "Poisson Regression",
                "StandardScaler + PoissonRegressor, clipped",
                f"{models['poisson']['mae']:.3f}",
                f"{models['poisson']['rmse']:.3f}",
                f"{models['poisson']['r2']:.3f}",
            ],
        ],
    )
    anchor = _append_para_after(
        anchor,
        "OLS achieves the lowest MAE (1.358 vs. 1.362); Poisson achieves the best RMSE and R². We submit Poisson "
        "because total_goals is non-negative count data, the log link enforces non-negativity by construction, "
        "and the competition pipeline was validated around Poisson GLM.",
    )

    anchor = _append_para_after(anchor, "6.3. Feature Importance Analysis", "Heading 2")
    anchor = _append_para_after(
        anchor,
        "Beyond aggregate error metrics, we examine which inputs drive predictions in each task.",
    )
    anchor = _append_para_after(anchor, "Main task — Poisson regression coefficients", "Heading 3")
    poisson_rows = []
    interpretations = {
        "league_goal_rate": "League scoring culture dominates expected totals.",
        "home_avg_goals_for": "Recent home attacking output raises expected goals.",
        "away_avg_goals_against": "Away defensive fragility increases total goals.",
    }
    for feat in poisson_imp["features"]:
        interp = interpretations.get(feat["feature"], "Rolling form or schedule signal.")
        poisson_rows.append(
            [str(feat["rank"]), feat["feature"], f"{feat['coefficient']:.3f}", interp]
        )
    anchor = _append_table_after(
        doc,
        anchor,
        ["Rank", "Feature", "Coefficient", "Football interpretation"],
        poisson_rows,
    )
    anchor = _append_figure_after(
        anchor,
        "poisson_feature_importance.png",
        "Figure 8. Top-10 absolute standardized Poisson coefficients (n = 110,938). "
        "league_goal_rate ranks first.",
    )
    anchor = _append_para_after(anchor, "Bonus task — LightGBM feature importance", "Heading 3")
    lgb_rows = [
        [str(feat["rank"]), feat["feature"], f"{feat['importance']:.1f}", "League/competition context."]
        for feat in lgb_imp["features"]
    ]
    anchor = _append_table_after(
        doc,
        anchor,
        ["Rank", "Feature", "Importance", "Football interpretation"],
        lgb_rows,
    )
    anchor = _append_figure_after(
        anchor,
        "lgb_feature_importance.png",
        "Figure 9. Top-10 LightGBM feature importances (gain) for the bonus W/D/L classifier.",
    )

    anchor = _append_para_after(anchor, "6.4. Error Analysis — Main Task", "Heading 2")
    anchor = _append_para_after(
        anchor,
        "Aggregate MAE (1.36 goals) summarizes typical error but hides systematic failure modes. "
        "We analyze Poisson residuals on the 22,187-match time-based validation set.",
    )
    anchor = _append_table_after(
        doc,
        anchor,
        ["Statistic", "Value"],
        [
            ["Mean residual (actual − predicted)", f"{error['residual_summary']['mean']:.3f}"],
            ["Std. dev. of residuals", f"{error['residual_summary']['std']:.3f}"],
            ["Median absolute error", f"{error['residual_summary']['median_abs_error']:.3f}"],
            ["90th percentile |error|", f"{error['residual_summary']['p90_abs_error']:.3f}"],
            ["99th percentile |error|", f"{error['residual_summary']['p99_abs_error']:.3f}"],
        ],
    )
    anchor = _append_figure_after(
        anchor,
        "error_analysis_pred_vs_actual.png",
        "Figure 10. Predicted vs. actual total goals on the validation set (n = 22,187). "
        "Diagonal reference; variance compression above 5 goals.",
    )
    anchor = _append_figure_after(
        anchor,
        "error_analysis_residual_histogram.png",
        "Figure 11. Histogram of prediction residuals (actual − predicted). Symmetric with heavy tails.",
    )
    cup = error["cup_vs_league_mae"]
    anchor = _append_table_after(
        doc,
        anchor,
        ["Subset", "n (valid)", "MAE"],
        [
            ["League (is_cup = 0)", f"{cup['league_matches']:,}", f"{cup['league_mae']:.3f}"],
            ["Cup (is_cup = 1)", f"{cup['cup_matches']:,}", f"{cup['cup_mae']:.3f}"],
        ],
    )
    _append_para_after(
        anchor,
        "Cup fixtures exhibit ~6.5% higher MAE than league matches. Worst-case outliers (top 20 in "
        "worst_cases.csv) are extreme blowouts and thin-coverage leagues — irreducible under our feature set.",
    )


def insert_section_6_extensions(doc: Document, benchmark: dict) -> None:
    if any(p.text.strip() == "6.1.1. Hyperparameter Selection Rationale" for p in doc.paragraphs):
        return
    tasks = benchmark["tasks"]
    lgb, cb, poisson = tasks["bonus_lightgbm"], tasks["bonus_catboost"], tasks["main_poisson"]

    main_heading = _main_task_results_heading(doc)
    idx_main = _find_paragraph(doc, main_heading)
    anchor = idx_main.insert_paragraph_before("6.1.1. Hyperparameter Selection Rationale")
    anchor.style = "Heading 2"
    anchor = _append_para_after(anchor, "Main task — Poisson regression", "Heading 3")
    anchor = _append_table_after(
        doc,
        anchor,
        ["Parameter", "Value", "Rationale"],
        [
            ["StandardScaler", "default", "IRLS converges across feature scales"],
            ["PoissonRegressor(max_iter=2000)", "sklearn defaults", "Count-data likelihood"],
            ["Validation split", "80/20 time-ordered", "No grid search on temporal holdout"],
            ["Prediction clip", "[0, p99(train)]", "Upper bound 8.0 goals"],
        ],
    )
    anchor = _append_para_after(anchor, "Bonus task — LightGBM, CatBoost, ensemble", "Heading 3")
    anchor = _append_table_after(
        doc,
        anchor,
        ["Parameter", "LightGBM", "CatBoost", "Rationale"],
        [
            ["Learning rate", "0.03", "0.03", "Paired with up to 5,000 trees"],
            ["Early stopping", "200 rounds", "200 rounds", "Aligns with Log-Loss metric"],
            ["Ensemble α", "OOF tuned", "OOF tuned", "Final ensemble Log-Loss 1.005"],
        ],
    )


def insert_section_6_computational(doc: Document, benchmark: dict) -> None:
    if any(p.text.strip() == "6.9. Computational Complexity and Running Time" for p in doc.paragraphs):
        return
    tasks = benchmark["tasks"]
    lgb, cb, poisson = tasks["bonus_lightgbm"], tasks["bonus_catboost"], tasks["main_poisson"]

    idx_7 = _find_paragraph(doc, "7. Discussion", style_prefix="Heading")
    anchor = idx_7.insert_paragraph_before("6.9. Computational Complexity and Running Time")
    anchor.style = "Heading 2"
    anchor = _append_para_after(
        anchor,
        "Wall-clock times measured via scripts/final_report_phase1_artifacts.py on a single local CPU run.",
    )
    anchor = _append_table_after(
        doc,
        anchor,
        ["Task", "Model", "Samples", "Features", "Wall-clock (s)", "Full estimate", "Complexity"],
        [
            [
                "Main",
                poisson["model"],
                f"{poisson['n_samples']:,}",
                str(poisson["n_features"]),
                str(poisson["wall_clock_seconds"]),
                "one full fit",
                poisson["big_o_estimate"],
            ],
            [
                "Bonus",
                "LightGBM (1/5 fold)",
                f"{lgb['n_samples_train_fold']:,}",
                str(lgb["n_features"]),
                str(lgb["wall_clock_seconds"]),
                f"~{lgb['full_5fold_estimate_seconds']:.0f}s ×5",
                lgb["big_o_estimate"],
            ],
            [
                "Bonus",
                "CatBoost (1/5 fold)",
                f"{cb['n_samples_train_fold']:,}",
                str(cb["n_features"]),
                str(cb["wall_clock_seconds"]),
                f"~{cb['full_5fold_estimate_seconds']:.0f}s ×5",
                cb["big_o_estimate"],
            ],
        ],
    )
    _append_para_after(
        anchor,
        f"Poisson trains in {poisson['wall_clock_seconds']}s; LightGBM ~{lgb['wall_clock_seconds']/60:.1f} min/fold; "
        f"CatBoost ~{cb['wall_clock_seconds']/60:.1f} min/fold.",
    )


def enhance_section_7(doc: Document) -> None:
    marker = "Validation R² ≈ 0.05 appears alarming out of context"
    if any(marker in p.text for p in doc.paragraphs):
        return
    anchor = _find_paragraph(doc, "MAE gain is real but small; football goal counts remain highly stochastic.")
    anchor = _append_para_after(
        anchor,
        "Validation R² ≈ 0.05 appears alarming out of context, but MAE ≈ 1.36 goals is practically reasonable "
        "on a target with σ ≈ 1.80. R² measures explained variance relative to the validation mean; when outcome "
        "noise dominates, even informative features yield small R². MAE reports typical goal-count error in "
        "interpretable units — off by ~1.4 goals per match, meaningfully better than the mean baseline (1.41).",
    )
    anchor = _find_paragraph(doc, "Probability outputs support betting-style evaluation via Log-Loss without forcing a single label.")
    anchor = _append_para_after(
        anchor,
        "Draws are structurally ambiguous: UMAP (§3.4.2) shows draw overlap with home/away regions; bonus draw "
        "recall ~5.7% under argmax reflects this geometry plus the 25% base rate. The model remains calibrated "
        "for probability submission via Log-Loss.",
    )
    anchor = _find_paragraph(doc, "No external data (injuries, odds); linear Poisson misses nonlinear interactions; draw class imbalance.")
    _append_para_after(
        anchor,
        "Football is a low-scoring, high-variance sport; pre-match rolling averages cannot encode match-day "
        "stochasticity. No player-level or xG data; COVID-era distribution shift (2020 = 64.5% of matches); "
        "blowouts in thin-coverage leagues remain honest limitations for future feature work.",
    )


def renumber_result_figures(doc: Document) -> None:
    mapping = {
        "Figure 7. MAE comparison": "Figure 12. MAE comparison",
        "Figure 8. OOF Log-Loss": "Figure 13. OOF Log-Loss",
        "Figure 9. Per-class recall": "Figure 14. Per-class recall",
        "Figure 10. Predicted label distribution on OOF": "Figure 15. Predicted label distribution on OOF",
        "Figure 11. Predicted label distribution on test": "Figure 16. Predicted label distribution on test",
        "Figure 1. MAE comparison": "Figure 12. MAE comparison",
        "Figure 2. OOF Log-Loss": "Figure 13. OOF Log-Loss",
        "Figure 3. Per-class recall": "Figure 14. Per-class recall",
        "Figure 4. Predicted label distribution on OOF": "Figure 15. Predicted label distribution on OOF",
        "Figure 5. Predicted label distribution on test": "Figure 16. Predicted label distribution on test",
    }
    for para in doc.paragraphs:
        text = para.text.strip()
        for old, new in mapping.items():
            if text.startswith(old) and not text.startswith(new):
                para.text = new + text[len(old) :]
                break


def update_section_9(doc: Document) -> None:
    heading = _find_paragraph(doc, "9. References to Project Files", style_prefix="Heading")
    nxt = heading._p.getnext()
    while nxt is not None and not (
        nxt.tag.endswith("}p")
        and "".join(t.text or "" for t in nxt.iter(qn("w:t"))).strip().startswith("10. Bibliography")
    ):
        following = nxt.getnext()
        if nxt.tag.endswith("}p"):
            texts = [t.text for t in nxt.iter(qn("w:t")) if t.text]
            text = "".join(texts).strip()
            if text.startswith("Source file"):
                break
            if text:
                nxt.getparent().remove(nxt)
        nxt = following

    intro = _insert_after(heading)
    intro.text = (
        "This report is reproducible from the following notebooks, scripts, and metric artifacts:"
    )
    metrics = _insert_after(intro)
    metrics.text = (
        "Canonical main-task metrics live in output/metrics.json (Poisson MAE 1.36, baseline MAE 1.41, R² 0.05). "
        "Bonus OOF Log-Loss for the final ensemble is 1.005."
    )

    table = doc.tables[-1]
    rows = [
        ("total_goals_linear_regression_solution.ipynb", "Main-task executable pipeline and test predictions."),
        ("football_match_probability_solution.ipynb", "Bonus W/D/L pipeline, OOF ensemble, submission CSV."),
        ("output/metrics.json", "Canonical main-task metrics and feature list."),
        ("total_goals_linear_regression_plan.md", "Total Goals design notes."),
        ("probability_time_series_plan.md", "Bonus classification design notes."),
        ("scripts/final_report_phase1_artifacts.py", "EDA/PCA/UMAP figures and running-time benchmarks."),
    ]
    while len(table.rows) > 1:
        table._tbl.remove(table.rows[1]._tr)
    while len(table.rows) < len(rows) + 1:
        table.add_row()
    for ri, (src, role) in enumerate(rows, start=1):
        table.rows[ri].cells[0].text = src
        table.rows[ri].cells[1].text = role


def add_bibliography(doc: Document) -> None:
    if any(p.text.strip() == "10. Bibliography" for p in doc.paragraphs):
        return
    doc.add_paragraph("10. Bibliography", style="Heading 1")
    entries = [
        "Cameron, A. C., & Trivedi, P. K. (2013). Regression Analysis of Count Data. Cambridge University Press.",
        "Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS.",
        "Prokhorenkova, L., et al. (2018). CatBoost: Unbiased Boosting with Categorical Features. NeurIPS.",
        "McInnes, L., et al. (2018). UMAP: Uniform Manifold Approximation and Projection. arXiv:1802.03426.",
        "Kaggle. Soccer Match Prediction Dataset — competition CSV source.",
    ]
    for i, entry in enumerate(entries, start=1):
        doc.add_paragraph(f"{i}. {entry}")


def update_toc(doc: Document) -> None:
    idx = _find_paragraph_index(doc, "0. Table of Contents")
    heading = doc.paragraphs[idx]
    # Remove prior TOC filler between this heading and the real section 1 heading
    while idx + 1 < len(doc.paragraphs):
        nxt = doc.paragraphs[idx + 1]
        if nxt.text.strip() == "1. Introduction" and nxt.style.name.startswith("Heading"):
            break
        nxt._element.getparent().remove(nxt._element)

    entries = [
        "1. Introduction",
        "2. Dataset and Problem Definition",
        "3. Project Process and Methodology",
        "4. Main Task - Total Goals Regression",
        "5. Bonus Advanced Task - Match Outcome Probability",
        "6. Experiments and Results",
        "7. Discussion",
        "8. Conclusions and Future Work",
        "9. References to Project Files",
        "10. Bibliography",
    ]
    cursor = heading
    for entry in entries:
        cursor = _append_para_after(cursor, entry)

    toc_field = _insert_after(cursor)
    run = toc_field.add_run()
    for fld_type in ("begin", "separate", "end"):
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), fld_type)
        run._r.append(el)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    run._r.insert(1, instr)


def insert_page_break_before_introduction(doc: Document) -> None:
    """Ensure section 1 starts on page 2 (title + TOC on page 1)."""
    intro = _find_paragraph(doc, "1. Introduction", style_prefix="Heading")
    prev = intro._p.getprevious()
    if prev is not None:
        br_el = prev.find(".//" + qn("w:br"))
        if br_el is not None and br_el.get(qn("w:type")) == "page":
            return
    page_p = OxmlElement("w:p")
    run = OxmlElement("w:r")
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    run.append(br)
    page_p.append(run)
    intro._p.addprevious(page_p)


def verify_toc_polish(doc: Document) -> list[str]:
    errors = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if "F9" in text or "Ctrl+A" in text:
            errors.append(f"TOC guidance line still present: {text!r}")
        if text.startswith(("3. Project Process", "6. Experiments")) and "§" in text:
            errors.append(f"TOC entry still contains section symbol: {text!r}")
    intro = _find_paragraph(doc, "1. Introduction", style_prefix="Heading")
    prev = intro._p.getprevious()
    if prev is None:
        errors.append("No page break paragraph before Introduction")
    else:
        br_el = prev.find(".//" + qn("w:br"))
        if br_el is None or br_el.get(qn("w:type")) != "page":
            errors.append("Page break missing immediately before Introduction")
    return errors


def verify_figures(doc: Document) -> list[str]:
    errors = []
    required_pngs = [
        "ml_pipeline_diagram.png",
        "eda_total_goals_histogram.png",
        "eda_hda_distribution.png",
        "eda_missing_rates.png",
        "eda_matches_by_year.png",
        "pca_main_task_2d.png",
        "umap_bonus_task_2d.png",
        "poisson_feature_importance.png",
        "lgb_feature_importance.png",
        "error_analysis_pred_vs_actual.png",
        "error_analysis_residual_histogram.png",
    ]
    for name in required_pngs:
        if not (FIG_DIR / name).exists():
            errors.append(f"Missing figure: {name}")
    for n in range(1, 17):
        if not any(p.text.strip().startswith(f"Figure {n}.") for p in doc.paragraphs):
            errors.append(f"Missing caption: Figure {n}")
    return errors


def main() -> int:
    if not DOCX_PATH.exists():
        print(f"ERROR: docx not found: {DOCX_PATH}", file=sys.stderr)
        return 1
    benchmark = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    poisson_imp = json.loads(POISSON_IMP_JSON.read_text(encoding="utf-8"))
    lgb_imp = json.loads(LGB_IMP_JSON.read_text(encoding="utf-8"))
    error = json.loads(ERROR_JSON.read_text(encoding="utf-8"))

    doc = Document(str(DOCX_PATH))
    _remove_misplaced_front_matter(doc)
    fix_title_line(doc)
    remove_v2_section_3_pipeline(doc)
    remove_section_3_extensions(doc)
    remove_section_6_extensions(doc)
    insert_pipeline_section(doc)
    insert_section_3_extensions(doc)
    insert_section_6_extensions(doc, benchmark)
    renumber_section_6_headings(doc, SECTION_6_V2_RENUMBER)
    renumber_result_figures(doc)
    insert_section_6_v2(doc, baseline, poisson_imp, lgb_imp, error)
    insert_section_6_computational(doc, benchmark)
    enhance_section_7(doc)
    update_section_9(doc)
    add_bibliography(doc)
    update_toc(doc)
    insert_page_break_before_introduction(doc)

    errors = verify_figures(doc) + verify_toc_polish(doc)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    doc.save(str(DOCX_PATH))
    print(f"OK updated {DOCX_PATH}")
    print(f"OK paragraphs: {len(doc.paragraphs)}, tables: {len(doc.tables)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
