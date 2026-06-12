#!/usr/bin/env python3
"""Generate presentation_total_goals.pptx from presentation_plan.md (THA-504, THA-559)."""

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


def add_feature_engineering_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_box.text_frame.text = "Feature engineering"
    title_box.text_frame.paragraphs[0].font.size = Pt(32)
    title_box.text_frame.paragraphs[0].font.bold = True

    bullets = [
        "18 features từ 10 trận lịch sử × 2 đội",
        "Bỏ win_rate/draw_rate/points — không predict số bàn",
    ]
    text_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.0), Inches(9), Inches(0.9))
    body = text_box.text_frame
    body.word_wrap = True
    for i, line in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = line
        p.font.size = Pt(16)

    headers = ["Nhóm", "Features", "Ý nghĩa", "Lý do"]
    rows = [
        [
            "Side stats (×2)",
            "avg goals for/against, goal diff, home rate, cup rate, rest days",
            "Phong độ ghi bàn, phòng thủ, sân nhà, lịch nghỉ",
            "Phản ánh sức tấn công & phòng ngự gần đây",
        ],
        [
            "Aggregate",
            "sum_avg_goals_for, sum_avg_goals_against",
            "Tổng sức tấn công/phòng thủ hai đội",
            "Khi cả hai mạnh tấn công → nhiều bàn",
        ],
        [
            "League",
            "league_goal_rate (mean-encoding, train-only)",
            "Nhịp bàn trung bình theo giải",
            "Mỗi giải có đặc thù riêng",
        ],
        [
            "Flags",
            "is_cup, missing rest days",
            "Trận cup; cờ thiếu dữ liệu",
            "Cup khác league; xử lý missing",
        ],
    ]
    table = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(0.3), Inches(2.0), Inches(9.4), Inches(3.2)
    ).table
    col_widths = [Inches(1.1), Inches(2.6), Inches(2.8), Inches(2.9)]
    for j, width in enumerate(col_widths):
        table.columns[j].width = width
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.size = Pt(12)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(val)
            cell.text_frame.paragraphs[0].font.size = Pt(11)
            cell.text_frame.word_wrap = True

    slide.notes_slide.notes_text_frame.text = (
        "Timing 4:30–6:00. Luồng: 10 trận lịch sử → 18 features. "
        "Bảng chi tiết features theo nhóm."
    )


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


def add_post_processing_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_box.text_frame.text = "Post-processing & output"
    title_box.text_frame.paragraphs[0].font.size = Pt(32)
    title_box.text_frame.paragraphs[0].font.bold = True

    bullets = [
        "Clip [0, p99≈8.0 bàn]",
        "Full refit 110.938 trận → predict test",
        "Output: metrics.json, preds_test.csv (~72k dòng)",
    ]
    text_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(4.2), Inches(2.5))
    body = text_box.text_frame
    body.word_wrap = True
    for i, line in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = line
        p.font.size = Pt(18)

    for img, top in (("metrics_json_preview.png", 1.1), ("preds_test_preview.png", 3.2)):
        path = ASSETS / img
        if path.exists():
            slide.shapes.add_picture(str(path), Inches(4.8), Inches(top), width=Inches(4.8))

    slide.notes_slide.notes_text_frame.text = (
        "Timing 9:30–10:45. Chuyển tiếp: nhường phần bonus W/D/L cho Hải."
    )


def add_wdl_results_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_box.text_frame.text = "Bonus — Kết quả OOF & takeaway"
    title_box.text_frame.paragraphs[0].font.size = Pt(32)
    title_box.text_frame.paragraphs[0].font.bold = True

    headers = ["Model", "OOF Log-Loss"]
    rows = [
        ["Uniform 1/3", "1.099"],
        ["Train prior", "1.073"],
        ["LightGBM", "1.023"],
        ["CatBoost", "1.005"],
        ["Ensemble", "1.005"],
    ]
    table = slide.shapes.add_table(6, 2, Inches(0.8), Inches(1.2), Inches(3.8), Inches(2.8)).table
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.size = Pt(16)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = val
            cell.text_frame.paragraphs[0].font.size = Pt(16)
            if row[0] == "Ensemble":
                cell.text_frame.paragraphs[0].font.bold = True

    bullets = slide.shapes.add_textbox(Inches(0.8), Inches(4.2), Inches(4.2), Inches(1.2))
    tf = bullets.text_frame
    tf.word_wrap = True
    for i, line in enumerate(
        [
            "Accuracy OOF: ~48.9% | Balanced Accuracy: ~42.1%",
            "Draw recall ~5.7% — mô hình thiên về home",
            "Log-Loss tốt ≠ dự đoán nhãn draw tốt",
        ]
    ):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(14)

    img_path = ASSETS / "wdl_logloss_comparison.png"
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(5.0), Inches(1.2), width=Inches(4.5))

    slide.notes_slide.notes_text_frame.text = (
        "Timing +2:45–+3:45. Số liệu theo probability_time_series_plan.md — OOF."
    )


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
            "Mục tiêu: MAE < baseline; pipeline reproducible (time split, anti-leakage)",
        ],
        "Timing 0:30–1:30.",
    )

    add_image_slide(
        prs,
        "Dữ liệu",
        [
            "Nguồn: lịch sử trận đa giải 2019–2026",
            "Train: 110.938 trận | Test: 72.711",
            "Mục tiêu: pipeline phân tích/dự đoán WC 2026",
            "10 trận lịch sử/đội + metadata",
            "Target: score (H-A) → total_goals",
        ],
        "dataset_preview.png",
        "Timing 1:30–3:00. Không share kết quả dự đoán WC.",
    )

    add_image_slide(
        prs,
        "EDA (Exploratory Data Analysis)",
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

    add_feature_engineering_slide(prs)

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

    add_post_processing_slide(prs)

    add_table_slide(
        prs,
        "Bonus — Bối cảnh: Tổng bàn → W/D/L",
        ["Thành phần", "Chi tiết"],
        [
            ["Bài toán", "Phân loại 3 lớp: home / draw / away"],
            ["Đầu ra", "Ma trận xác suất [p_home, p_draw, p_away] (tổng = 1)"],
            ["Metric", "Multi-class Log-Loss (không chỉ Accuracy)"],
            ["Liên kết", "Total Goals → có bao nhiêu bàn; W/D/L → ai thắng"],
        ],
        "Timing +0:00–+0:45. Phần bonus GBDT — LightGBM + CatBoost.",
    )

    add_table_slide(
        prs,
        "Bonus — Feature engineering",
        ["Nhóm", "Ví dụ feature", "Lý do"],
        [
            ["Phong độ", "points_avg_5, win_rate_10, goals_for_avg_3", "Form gần đây"],
            ["Rating", "rating_diff_avg, rating_diff_std_10", "Chênh sức mạnh"],
            ["Bối cảnh", "same_coach_rate_10, rest_days_avg_5", "Ổn định HLV, lịch thi đấu"],
            ["Đối chiếu", "diff_points_avg_5, venue_form_diff", "Home − away"],
        ],
        "Timing +0:45–+1:45. Anti-leakage: loại score và target.",
    )

    add_table_slide(
        prs,
        "Bonus — LightGBM + CatBoost & validation",
        ["Chiến lược", "Mục đích"],
        [
            ["Baseline uniform 1/3 & train-prior", "So sánh tối thiểu"],
            ["Stratified 5-Fold OOF", "Đánh giá Log-Loss; tối ưu trọng số ensemble"],
            ["Time holdout 20% cuối", "Phát hiện temporal drift"],
        ],
        "Timing +1:45–+2:45. Ensemble blend LGBM + CatBoost; clip + normalize.",
    )

    add_wdl_results_slide(prs)

    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Kết luận & Q&A"
    slide.placeholders[1].text = (
        "1. Bài toán rõ — regression total goals cho WC 2026; đo MAE/RMSE/R²\n"
        "2. Pipeline reproducible — time split, anti-leakage, notebook Run All\n"
        "3. Poisson beat baseline — MAE 1.362 vs 1.406\n"
        "4. Bonus W/D/L — GBDT ensemble, Log-Loss 1.005 OOF\n\n"
        "Ecosystem: Total goals → W/D/L probability (submission Kaggle)\n\n"
        "Cảm ơn — Mở phần hỏi đáp"
    )
    slide.notes_slide.notes_text_frame.text = "Timing 14:45–15:00 + Q&A."

    prs.save(OUT)
    print(f"Wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
