#!/usr/bin/env python3
"""Export metrics.json and preds_test.csv preview images for presentation slides."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "output" / "metrics.json"
PREDS_PATH = ROOT / "output" / "preds_test.csv"
OUT_DIR = ROOT / "presentation_assets"


def export_metrics_preview(metrics: dict, path: Path) -> None:
    rows = [
        ("baseline_mae", f"{metrics['baseline_mae']:.3f}"),
        ("poisson_mae", f"{metrics['poisson_mae']:.3f}"),
        ("poisson_rmse", f"{metrics['poisson_rmse']:.3f}"),
        ("poisson_r2", f"{metrics['poisson_r2']:.3f}"),
        ("n_train / n_valid", f"{metrics['n_train']:,} / {metrics['n_valid']:,}"),
        ("n_full_train", f"{metrics['n_full_train']:,}"),
        ("pred_clip (p99)", f"{metrics['pred_clip_upper_p99_full']:.1f} bàn"),
    ]

    fig = plt.figure(figsize=(8, 5.5))
    fig.patch.set_facecolor("#FAFAFA")
    ax = fig.add_subplot(111)
    ax.axis("off")

    ax.text(
        0.02,
        0.95,
        "output/metrics.json — pipeline summary",
        fontsize=14,
        fontweight="bold",
        va="top",
        transform=ax.transAxes,
    )
    ax.text(
        0.02,
        0.88,
        f"Model: {metrics['model']}  |  Features: {metrics['n_features']}  |  League encoding: {metrics['league_encoding']}",
        fontsize=10,
        color="#555555",
        va="top",
        transform=ax.transAxes,
    )

    table = ax.table(
        cellText=[[k, v] for k, v in rows],
        colLabels=["Field", "Value"],
        loc="center",
        cellLoc="left",
        bbox=[0.02, 0.08, 0.96, 0.72],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.5)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#ECF0F1")
        if col == 0:
            cell.set_text_props(fontweight="bold")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def export_preds_preview(preds: pd.DataFrame, path: Path) -> None:
    sample = preds.head(5).copy()
    sample["total_goals_pred"] = sample["total_goals_pred"].map(lambda x: f"{x:.4f}")

    fig = plt.figure(figsize=(8, 5.5))
    fig.patch.set_facecolor("#FAFAFA")
    ax = fig.add_subplot(111)
    ax.axis("off")

    ax.text(
        0.02,
        0.95,
        "output/preds_test.csv — sample predictions",
        fontsize=14,
        fontweight="bold",
        va="top",
        transform=ax.transAxes,
    )
    ax.text(
        0.02,
        0.88,
        f"Tổng {len(preds):,} dòng  |  Cột: id, total_goals_pred",
        fontsize=10,
        color="#555555",
        va="top",
        transform=ax.transAxes,
    )

    table = ax.table(
        cellText=sample.values,
        colLabels=sample.columns,
        loc="center",
        cellLoc="left",
        bbox=[0.02, 0.15, 0.96, 0.65],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.6)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2874A6")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#EBF5FB")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    if not METRICS_PATH.exists():
        raise SystemExit(f"Missing {METRICS_PATH}")
    if not PREDS_PATH.exists():
        raise SystemExit(f"Missing {PREDS_PATH}")

    with METRICS_PATH.open(encoding="utf-8") as f:
        metrics = json.load(f)
    preds = pd.read_csv(PREDS_PATH)

    metrics_path = OUT_DIR / "metrics_json_preview.png"
    preds_path = OUT_DIR / "preds_test_preview.png"

    export_metrics_preview(metrics, metrics_path)
    export_preds_preview(preds, preds_path)

    for p in (metrics_path, preds_path):
        if not p.exists() or p.stat().st_size < 1000:
            raise SystemExit(f"Failed to write {p}")
        print(f"OK {p} ({p.stat().st_size} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
