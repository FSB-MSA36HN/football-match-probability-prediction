#!/usr/bin/env python3
"""Export EDA / metric charts for presentation_plan.md slides (THA-503)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
OUT_DIR = ROOT / "presentation_assets"
METRICS_PATH = ROOT / "output" / "metrics.json"
VALID_RATIO = 0.2
_SCORE_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")

STAT_BASES = (
    "avg_goals_for",
    "avg_goals_against",
    "avg_goal_diff",
    "hist_play_home_rate",
    "hist_cup_rate",
    "days_since_last",
)


def parse_total_goals(score):
    m = _SCORE_RE.match(str(score))
    if not m:
        return np.nan
    return int(m.group(1)) + int(m.group(2))


def _cols(prefix, base, n=10):
    return [f"{prefix}_{base}_{i}" for i in range(1, n + 1)]


def _safe_mean(df, cols):
    return df[cols].astype("float32").mean(axis=1, skipna=True)


def _days_since_last_match(df, which):
    match_dt = pd.to_datetime(df["match_date"], errors="coerce")
    last_dt = pd.to_datetime(df[f"{which}_team_history_match_date_1"], errors="coerce")
    delta = (match_dt - last_dt).dt.total_seconds() / (60 * 60 * 24)
    return delta.astype("float32")


def rest_days_impute_values(df, row_idx=None):
    sub = df if row_idx is None else df.iloc[row_idx]
    values = {}
    for which in ("home", "away"):
        raw = _days_since_last_match(sub, which)
        med = float(raw.median(skipna=True))
        values[which] = med if np.isfinite(med) else 7.0
    return values


def _build_side_stats(df, rest_days_fill=None):
    side = {}
    side["is_cup"] = pd.to_numeric(df.get("is_cup", 0), errors="coerce").fillna(0).astype("int8")

    for which in ("home", "away"):
        g_cols = _cols(f"{which}_team_history", "goal")
        og_cols = _cols(f"{which}_team_history", "opponent_goal")

        side[f"{which}_avg_goals_for"] = _safe_mean(df, g_cols)
        side[f"{which}_avg_goals_against"] = _safe_mean(df, og_cols)
        side[f"{which}_avg_goal_diff"] = side[f"{which}_avg_goals_for"] - side[f"{which}_avg_goals_against"]

        hp_cols = _cols(f"{which}_team_history", "is_play_home")
        hc_cols = _cols(f"{which}_team_history", "is_cup")
        side[f"{which}_hist_play_home_rate"] = _safe_mean(df, hp_cols)
        side[f"{which}_hist_cup_rate"] = _safe_mean(df, hc_cols)

        raw_days = _days_since_last_match(df, which)
        side[f"{which}_missing_rest_days"] = raw_days.isna().astype("int8")
        fill = rest_days_fill[which] if rest_days_fill else float(raw_days.median(skipna=True) or 7.0)
        side[f"{which}_days_since_last"] = raw_days.fillna(fill).astype("float32")

    return side


def league_goal_encoding(df, y, row_idx=None):
    sub = df if row_idx is None else df.iloc[row_idx]
    y_sub = y if row_idx is None else y.iloc[row_idx]
    global_mean = float(y_sub.mean())
    league_map = y_sub.groupby(sub["league_id"].values).mean().astype("float32").to_dict()
    return league_map, global_mean


def build_features(df, rest_days_fill=None, league_map=None, global_mean=None):
    side = _build_side_stats(df, rest_days_fill)

    X = pd.DataFrame(index=df.index)
    X["is_cup"] = side["is_cup"]
    X["home_missing_rest_days"] = side["home_missing_rest_days"]
    X["away_missing_rest_days"] = side["away_missing_rest_days"]

    for base in STAT_BASES:
        X[f"home_{base}"] = side[f"home_{base}"].astype("float32")
        X[f"away_{base}"] = side[f"away_{base}"].astype("float32")

    X["sum_avg_goals_for"] = (side["home_avg_goals_for"] + side["away_avg_goals_for"]).astype("float32")
    X["sum_avg_goals_against"] = (side["home_avg_goals_against"] + side["away_avg_goals_against"]).astype("float32")

    if league_map is not None:
        fallback = global_mean if global_mean is not None else 0.0
        X["league_goal_rate"] = df["league_id"].map(league_map).fillna(fallback).astype("float32")

    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def time_split_by_match_date(df, valid_ratio=0.2):
    dt = pd.to_datetime(df["match_date"], errors="coerce")
    order = np.argsort(dt.values.astype("datetime64[ns]"))
    n = len(df)
    n_valid = int(n * valid_ratio)
    valid_idx = order[-n_valid:]
    train_idx = order[:-n_valid]
    return train_idx, valid_idx


def clip_predictions(pred, upper_bound):
    return np.clip(pred.astype("float32"), 0.0, float(upper_bound))


def load_labeled_data():
    train = pd.read_csv(DATA_DIR / "train.csv", low_memory=False)
    scores = pd.read_csv(DATA_DIR / "train_target_and_scores.csv", low_memory=False)[["id", "score"]]
    scores["total_goals"] = scores["score"].map(parse_total_goals)

    df = train.merge(scores[["id", "total_goals"]], on="id", how="inner")
    df = df.dropna(subset=["total_goals"])
    y_all = df["total_goals"].astype("float32")
    return df, y_all


def fit_valid_predictions(df, y_all):
    train_idx, valid_idx = time_split_by_match_date(df, valid_ratio=VALID_RATIO)
    rest_fill = rest_days_impute_values(df, train_idx)
    league_map, global_mean = league_goal_encoding(df, y_all, train_idx)
    X_all = build_features(df, rest_days_fill=rest_fill, league_map=league_map, global_mean=global_mean)

    X_train = X_all.iloc[train_idx]
    y_train = y_all.iloc[train_idx]
    X_valid = X_all.iloc[valid_idx]
    y_valid = y_all.iloc[valid_idx]

    pred_upper = float(np.quantile(y_train.to_numpy(), 0.99))
    model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    model.fit(X_train, y_train)
    pred_valid = clip_predictions(model.predict(X_valid), pred_upper)
    return y_valid.to_numpy(), pred_valid


def export_histogram(y_all: pd.Series, path: Path) -> None:
    mean_val = float(y_all.mean())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(y_all, bins=range(0, 12), edgecolor="black", alpha=0.75, color="#4C72B0")
    ax.axvline(mean_val, color="#C44E52", linestyle="--", linewidth=1.5, label=f"Mean = {mean_val:.2f}")
    ax.set_title("Phân phối total_goals (train)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Tổng bàn / trận")
    ax.set_ylabel("Số trận")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def export_mae_comparison(metrics: dict, path: Path) -> None:
    baseline_mae = metrics["baseline_mae"]
    poisson_mae = metrics["poisson_mae"]
    labels = ["Baseline\n(mean)", "PoissonRegressor"]
    values = [baseline_mae, poisson_mae]
    colors = ["#95A5A6", "#2ECC71"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", width=0.55)
    ax.set_title("So sánh MAE trên valid set (20% cuối)", fontsize=14, fontweight="bold")
    ax.set_ylabel("MAE (bàn/trận)")
    ax.set_ylim(0, max(values) * 1.15)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    improvement = (baseline_mae - poisson_mae) / baseline_mae * 100
    ax.text(
        0.5,
        0.02,
        f"Poisson thấp hơn baseline ~{improvement:.1f}%",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        style="italic",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def export_wdl_logloss_comparison(path: Path) -> None:
    """OOF Log-Loss from probability_time_series_plan.md (rounded for slides)."""
    labels = ["Uniform\n1/3", "Train\nprior", "LightGBM", "CatBoost", "Ensemble"]
    values = [1.099, 1.073, 1.023, 1.005, 1.005]
    colors = ["#95A5A6", "#BDC3C7", "#3498DB", "#9B59B6", "#2ECC71"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", width=0.6)
    ax.set_title("W/D/L — OOF Log-Loss (càng thấp càng tốt)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Log-Loss")
    ax.set_ylim(0.98, 1.12)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.axhline(1.099, color="#E74C3C", linestyle=":", linewidth=1, alpha=0.6, label="Uniform baseline")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def export_pred_vs_actual(y_valid, pred_valid, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_valid, pred_valid, alpha=0.15, s=8, color="#4C72B0", edgecolors="none")
    lim_max = max(float(y_valid.max()), float(pred_valid.max())) + 0.5
    ax.plot([0, lim_max], [0, lim_max], "--", color="#C44E52", linewidth=1.5, label="Perfect prediction")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("Thực tế (valid set)")
    ax.set_ylabel("Dự đoán Poisson")
    ax.set_title("Predicted vs Actual — valid set", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not METRICS_PATH.exists():
        print(f"Missing metrics file: {METRICS_PATH}", file=sys.stderr)
        return 1

    with METRICS_PATH.open(encoding="utf-8") as f:
        metrics = json.load(f)

    df, y_all = load_labeled_data()
    y_valid, pred_valid = fit_valid_predictions(df, y_all)

    export_histogram(y_all, OUT_DIR / "total_goals_histogram.png")
    export_mae_comparison(metrics, OUT_DIR / "mae_comparison.png")
    export_pred_vs_actual(y_valid, pred_valid, OUT_DIR / "pred_vs_actual_scatter.png")
    export_wdl_logloss_comparison(OUT_DIR / "wdl_logloss_comparison.png")

    for name in (
        "total_goals_histogram.png",
        "mae_comparison.png",
        "pred_vs_actual_scatter.png",
        "wdl_logloss_comparison.png",
    ):
        p = OUT_DIR / name
        if not p.exists() or p.stat().st_size < 1000:
            print(f"Failed to create valid PNG: {p}", file=sys.stderr)
            return 1
        print(f"OK {p} ({p.stat().st_size} bytes)")

    print(
        f"Metrics: baseline_mae={metrics['baseline_mae']:.3f}, "
        f"poisson_mae={metrics['poisson_mae']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
