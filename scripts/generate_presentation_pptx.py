#!/usr/bin/env python3
"""Generate presentation_total_goals.pptx from presentation_plan.md (THA-504)."""

from pathlib import Path

from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "presentation_assets"
OUT = ROOT / "presentation_total_goals.pptx"


def add_title_slide(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle


def add_bullet_slide(prs, title, bullets, notes=None):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    body = slide.shapes.placeholders[1].text_frame
    body.clear()
    for i, line in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = line
        p.level = 0
        p.font.size = Pt(20)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes


def add_image_slide(prs, title, bullets, image_name, notes=None):
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # blank
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    tf = title_box.text_frame
    tf.text = title
    tf.paragraphs[0].font.size = Pt(32)
    tf.paragraphs[0].font.bold = True

    img_path = ASSETS / image_name
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(5.2), Inches(1.2), width=Inches(4.3))

    text_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(4.5), Inches(5))
    body = text_box.text_frame
    body.word_wrap = True
    for i, line in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = line
        p.font.size = Pt(18)

    if notes:
        slide.notes_slide.notes_text_frame.text = notes


def add_table_slide(prs, title, headers, rows, notes=None):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_box.text_frame.text = title
    title_box.text_frame.paragraphs[0].font.size = Pt(32)
    title_box.text_frame.paragraphs[0].font.bold = True

    n_rows = len(rows) + 1
    n_cols = len(headers)
    table = slide.shapes.add_table(n_rows, n_cols, Inches(0.8), Inches(1.5), Inches(8.4), Inches(0.4 * n_rows)).table
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.size = Pt(18)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            table.cell(i, j).text = str(val)
            table.cell(i, j).text_frame.paragraphs[0].font.size = Pt(18)

    if notes:
        slide.notes_slide.notes_text_frame.text = notes


def add_results_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_box.text_frame.text = "Kết quả (valid set)"
    title_box.text_frame.paragraphs[0].font.size = Pt(32)
    title_box.text_frame.paragraphs[0].font.bold = True

    headers = ["Metric", "Baseline", "Poisson"]
    rows = [
        ["MAE", "1.406", "1.362"],
        ["RMSE", "1.755", "1.700"],
        ["R²", "—", "0.050"],
    ]
    table = slide.shapes.add_table(4, 3, Inches(0.8), Inches(1.3), Inches(4.5), Inches(2.2)).table
    for j, h in enumerate(headers):
        table.cell(0, j).text = h
        table.cell(0, j).text_frame.paragraphs[0].font.bold = True
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            table.cell(i, j).text = val

    note = slide.shapes.add_textbox(Inches(0.8), Inches(3.7), Inches(4.5), Inches(1.2))
    note.text_frame.text = "Beat baseline ~3% MAE. R² thấp — signal có nhưng yếu."

    for img, left in (("mae_comparison.png", 5.2), ("pred_vs_actual_scatter.png", 7.0)):
        path = ASSETS / img
        if path.exists():
            slide.shapes.add_picture(str(path), Inches(left), Inches(1.3), width=Inches(2.0))

    slide.notes_slide.notes_text_frame.text = "Timing 8:00–9:30. Số từ metrics.json."


def main():
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(5.625)

    add_title_slide(
        prs,
        "Football Match Probability Prediction",
        "Total Goals — Dự đoán tổng số bàn thắng\nMachine Learning · World Cup 2026 context",
    )
    prs.slides[-1].notes_slide.notes_text_frame.text = "Timing 0:00–0:30. Hook: beat baseline."

    add_bullet_slide(
        prs,
        "Vấn đề & mục tiêu",
        [
            "Vấn đề: Dự đoán tổng số bàn thắng trước khi trận diễn ra",
            "Ứng dụng: Over/Under betting, fantasy, input W/D/L (Thắng/Hòa/Thua)",
            "Mục tiêu: MAE < baseline; pipeline reproducible (Run All notebook)",
        ],
        "Timing 0:30–1:30.",
    )

    add_image_slide(
        prs,
        "Dữ liệu",
        [
            "Nguồn: Kaggle 2019–2021, đa giải",
            "Train: 110.938 trận (12/2019–05/2021) | Test: 72.711 (05/2021–11/2021)",
            "10 trận lịch sử/đội + metadata",
            "Target: score (H-A) → total_goals",
            "Mean ≈ 2.80 bàn/trận",
        ],
        "total_goals_histogram.png",
        "Timing 1:30–3:00.",
    )

    add_image_slide(
        prs,
        "EDA highlights",
        [
            "Phân phối lệch phải, mode 2–3 bàn",
            "Cup vs league (flag is_cup)",
            "Missing rest days → impute train-only",
            "Valid = 20% cuối (02–05/2021)",
            "→ Count data, không Gaussian",
        ],
        "total_goals_histogram.png",
        "Timing 3:00–4:30.",
    )

    add_bullet_slide(
        prs,
        "Feature engineering",
        [
            "18 features từ 10 trận lịch sử × 2 đội",
            "4 nhóm: side stats, aggregate, league encoding, flags",
            "Bỏ win_rate/draw_rate/points — không predict số bàn",
        ],
        "Timing 4:30–6:00.",
    )

    add_table_slide(
        prs,
        "Tránh leakage",
        ["Quyết định", "Chi tiết"],
        [
            ["Time-based split", "80% cũ train, 20% mới valid"],
            ["league_goal_rate", "Mean-encoding chỉ train fold"],
            ["rest_days", "Impute median chỉ train fold"],
            ["score", "Không dùng làm feature"],
        ],
        "Timing 6:00–7:00.",
    )

    add_table_slide(
        prs,
        "Lựa chọn model",
        ["", "Baseline", "PoissonRegressor"],
        [
            ["Predict", "Mean ≈ 2.80", "Poisson + StandardScaler"],
            ["Count data", "Không", "Có — output ≥ 0"],
            ["Linear Regression", "Predict âm", "Không cần clip"],
        ],
        "Timing 7:00–8:00.",
    )

    add_results_slide(prs)

    add_bullet_slide(
        prs,
        "Post-processing & output",
        [
            "Clip [0, p99≈8.0 bàn]",
            "Full refit 110.938 trận → predict test",
            "Output: metrics.json, preds_test.csv (~72k dòng)",
        ],
        "Timing 9:30–10:15.",
    )

    add_bullet_slide(
        prs,
        "Pipeline & reproducibility",
        [
            "Notebook: total_goals_linear_regression_solution.ipynb",
            "Run All — self-contained, không import ngoài",
            "VALID_RATIO=0.2, RANDOM_STATE=42",
        ],
        "Timing 10:15–11:00.",
    )

    add_table_slide(
        prs,
        "Hạn chế & hướng cải thiện",
        ["Hạn chế", "Hướng cải thiện"],
        [
            ["R² ~0.05", "xG, lineup, weather"],
            ["18 features", "SHAP / feature selection"],
            ["Poisson đơn giản", "NegBin, gradient boosting"],
            ["Chưa ensemble", "LightGBM (như W/D/L)"],
        ],
        "Timing 11:00–11:45.",
    )

    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Kết luận & Q&A"
    slide.placeholders[1].text = (
        "1. Bài toán rõ — regression total goals\n"
        "2. Pipeline reproducible — time split, anti-leakage\n"
        "3. Poisson beat baseline — MAE 1.362 vs 1.406\n\n"
        "Cảm ơn — Mở phần hỏi đáp"
    )
    slide.notes_slide.notes_text_frame.text = "Timing 11:45–12:00 + Q&A."

    prs.save(OUT)
    print(f"Wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
