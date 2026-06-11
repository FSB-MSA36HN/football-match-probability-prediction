#!/usr/bin/env python3
"""Export dataset preview image for presentation slide 3 (THA-551)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
OUT_PATH = ROOT / "presentation_assets" / "dataset_preview.png"

PREVIEW_COLS = [
    "id",
    "home_team_name",
    "away_team_name",
    "match_date",
    "league_name",
    "is_cup",
]


def main() -> int:
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    if not train_path.exists():
        raise SystemExit(f"Missing {train_path}")

    train = pd.read_csv(train_path, usecols=PREVIEW_COLS, low_memory=False, nrows=5)
    n_train = sum(1 for _ in open(train_path, encoding="utf-8")) - 1
    n_test = sum(1 for _ in open(test_path, encoding="utf-8")) - 1 if test_path.exists() else 0
    n_cols = len(pd.read_csv(train_path, nrows=0).columns)

    dates = pd.read_csv(train_path, usecols=["match_date"], low_memory=False)
    dates = pd.to_datetime(dates["match_date"], errors="coerce")
    date_min = dates.min().strftime("%Y-%m-%d") if dates.notna().any() else "—"
    date_max = dates.max().strftime("%Y-%m-%d") if dates.notna().any() else "—"

    fig = plt.figure(figsize=(12, 7))
    fig.patch.set_facecolor("#FAFAFA")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.35, 0.65], hspace=0.25)

    ax_meta = fig.add_subplot(gs[0])
    ax_meta.axis("off")
    meta_lines = [
        "Dataset preview — Football Match Probability Prediction",
        f"train.csv: {n_train:,} trận  |  test.csv: {n_test:,} trận  |  {n_cols} cột/feature",
        f"Khoảng thời gian train: {date_min} → {date_max}  |  Mục tiêu: pipeline WC 2026 (không share kết quả dự đoán)",
    ]
    ax_meta.text(
        0.02,
        0.85,
        meta_lines[0],
        fontsize=14,
        fontweight="bold",
        va="top",
        transform=ax_meta.transAxes,
    )
    ax_meta.text(0.02, 0.55, meta_lines[1], fontsize=11, va="top", transform=ax_meta.transAxes)
    ax_meta.text(0.02, 0.25, meta_lines[2], fontsize=10, va="top", color="#555555", transform=ax_meta.transAxes)

    ax_table = fig.add_subplot(gs[1])
    ax_table.axis("off")
    display = train.copy()
    display["match_date"] = pd.to_datetime(display["match_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    display["is_cup"] = display["is_cup"].map({True: "Yes", False: "No", 1: "Yes", 0: "No"}).fillna("No")
    for col in ("home_team_name", "away_team_name", "league_name"):
        display[col] = display[col].astype(str).str.slice(0, 18)

    table = ax_table.table(
        cellText=display.values,
        colLabels=display.columns,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#ECF0F1")

    ax_table.set_title("Sample rows (5 dòng đầu train.csv)", fontsize=11, pad=8)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    if not OUT_PATH.exists() or OUT_PATH.stat().st_size < 1000:
        raise SystemExit(f"Failed to write {OUT_PATH}")
    print(f"OK {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
