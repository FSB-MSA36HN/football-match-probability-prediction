#!/usr/bin/env python3
"""
Dự đoán tổng số bàn thắng (total_goals) bằng PoissonRegressor.

Port từ notebook `total_goals_linear_regression_solution.ipynb` — logic giữ nguyên,
thêm comment tiếng Việt cho người mới học ML.

Đọc kèm: `total_goals_linear_regression_explanation.md`

Chạy:
    python total_goals_linear_regression_solution.py

Outputs:
    output/metrics.json
    output/preds_test.csv
    output/eda_total_goals.png  (biểu đồ EDA, tùy chọn)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Không cần GUI khi chạy script
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Cấu hình — mirror notebook section 1
# ---------------------------------------------------------------------------
DATA_DIR = Path("dataset")
OUT_DIR = Path("output")
RANDOM_STATE = 42
VALID_RATIO = 0.2  # 20% trận mới nhất dùng làm validation (time-based split)

_SCORE_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")

# 6 loại thống kê mỗi đội (home/away) → 12 features + tổng hợp + league + flags = 18
STAT_BASES = (
    "avg_goals_for",
    "avg_goals_against",
    "avg_goal_diff",
    "hist_play_home_rate",
    "hist_cup_rate",
    "days_since_last",
)


def parse_total_goals(score: object) -> float:
    """Chuyển chuỗi tỉ số '2-1' thành tổng bàn (3). Trả về NaN nếu format không hợp lệ."""
    m = _SCORE_RE.match(str(score))
    if not m:
        return np.nan
    return int(m.group(1)) + int(m.group(2))


def _cols(prefix: str, base: str, n: int = 10) -> list[str]:
    """Tạo tên cột lịch sử 10 trận, ví dụ home_team_history_goal_1 … _10."""
    return [f"{prefix}_{base}_{i}" for i in range(1, n + 1)]


def _safe_mean(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Trung bình theo hàng, bỏ qua NaN — dùng cho thống kê 10 trận gần nhất."""
    return df[cols].astype("float32").mean(axis=1, skipna=True)


def _days_since_last_match(df: pd.DataFrame, which: str) -> pd.Series:
    """Số ngày từ trận gần nhất đến trận hiện tại (home hoặc away)."""
    match_dt = pd.to_datetime(df["match_date"], errors="coerce")
    last_dt = pd.to_datetime(df[f"{which}_team_history_match_date_1"], errors="coerce")
    delta = (match_dt - last_dt).dt.total_seconds() / (60 * 60 * 24)
    return delta.astype("float32")


def rest_days_impute_values(df: pd.DataFrame, row_idx: np.ndarray | None = None) -> dict[str, float]:
    """
    Median ngày nghỉ để điền chỗ thiếu.

    row_idx: chỉ tính trên train fold → tránh data leakage khi validate.
    """
    sub = df if row_idx is None else df.iloc[row_idx]
    values: dict[str, float] = {}
    for which in ("home", "away"):
        raw = _days_since_last_match(sub, which)
        med = float(raw.median(skipna=True))
        values[which] = med if np.isfinite(med) else 7.0
    return values


def _build_side_stats(df: pd.DataFrame, rest_days_fill: dict[str, float] | None = None) -> dict:
    """Tính thống kê phong độ 10 trận gần nhất cho đội nhà và đội khách."""
    side: dict = {}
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


def league_goal_encoding(
    df: pd.DataFrame,
    y: pd.Series,
    row_idx: np.ndarray | None = None,
) -> tuple[dict, float]:
    """
    Mean-encoding: mỗi league_id → trung bình total_goals.

    Chỉ tính trên row_idx (train fold) khi validate — tránh leakage từ tương lai.
    """
    sub = df if row_idx is None else df.iloc[row_idx]
    y_sub = y if row_idx is None else y.iloc[row_idx]
    global_mean = float(y_sub.mean())
    league_map = y_sub.groupby(sub["league_id"].values).mean().astype("float32").to_dict()
    return league_map, global_mean


def build_features(
    df: pd.DataFrame,
    rest_days_fill: dict[str, float] | None = None,
    league_map: dict | None = None,
    global_mean: float | None = None,
) -> pd.DataFrame:
    """Ghép 18 features số từ metadata trận + lịch sử 10 trận mỗi đội."""
    side = _build_side_stats(df, rest_days_fill)

    X = pd.DataFrame(index=df.index)
    X["is_cup"] = side["is_cup"]
    X["home_missing_rest_days"] = side["home_missing_rest_days"]
    X["away_missing_rest_days"] = side["away_missing_rest_days"]

    for base in STAT_BASES:
        X[f"home_{base}"] = side[f"home_{base}"].astype("float32")
        X[f"away_{base}"] = side[f"away_{base}"].astype("float32")

    X["sum_avg_goals_for"] = (side["home_avg_goals_for"] + side["away_avg_goals_for"]).astype("float32")
    X["sum_avg_goals_against"] = (
        side["home_avg_goals_against"] + side["away_avg_goals_against"]
    ).astype("float32")

    if league_map is not None:
        fallback = global_mean if global_mean is not None else 0.0
        X["league_goal_rate"] = df["league_id"].map(league_map).fillna(fallback).astype("float32")

    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def time_split_by_match_date(df: pd.DataFrame, valid_ratio: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """
    Chia train/valid theo thời gian — không shuffle random.

    80% trận cũ nhất = train, 20% trận mới nhất = valid (giống dự đoán tương lai).
    """
    dt = pd.to_datetime(df["match_date"], errors="coerce")
    order = np.argsort(dt.values.astype("datetime64[ns]"))
    n = len(df)
    n_valid = int(n * valid_ratio)
    valid_idx = order[-n_valid:]
    train_idx = order[:-n_valid]
    return train_idx, valid_idx


def _rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error — phạt nặng sai số lớn hơn MAE."""
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def clip_predictions(pred: np.ndarray, upper_bound: float) -> np.ndarray:
    """Cắt dự đoán trong [0, p99] — tránh dự đoán quá cao cho trận hiếm."""
    return np.clip(pred.astype("float32"), 0.0, float(upper_bound))


def load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Đọc CSV, merge target, trả về (df_train_labeled, y_all, test_df)."""
    train = pd.read_csv(DATA_DIR / "train.csv", low_memory=False)
    scores = pd.read_csv(DATA_DIR / "train_target_and_scores.csv", low_memory=False)[["id", "score"]]
    scores["total_goals"] = scores["score"].map(parse_total_goals)

    df = train.merge(scores[["id", "total_goals"]], on="id", how="inner")
    df = df.dropna(subset=["total_goals"])
    y_all = df["total_goals"].astype("float32")

    test_df = pd.read_csv(DATA_DIR / "test.csv", low_memory=False)
    return df, y_all, test_df


def run_eda(df: pd.DataFrame, y_all: pd.Series, out_path: Path) -> None:
    """Vẽ histogram total_goals và tỷ lệ thiếu lịch sử — lưu PNG thay vì plt.show()."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(y_all, bins=range(0, 12), edgecolor="black", alpha=0.7)
    axes[0].set_title("Phân phối total_goals")
    axes[0].set_xlabel("Tổng bàn")
    axes[0].set_ylabel("Số trận")

    missing_home = df["home_team_history_match_date_1"].isna().mean()
    missing_away = df["away_team_history_match_date_1"].isna().mean()
    axes[1].bar(["home_history", "away_history"], [missing_home, missing_away])
    axes[1].set_title("Tỷ lệ thiếu lịch sử trận gần nhất")
    axes[1].set_ylabel("Missing rate")

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"EDA saved: {out_path}")
    print(f"Missing rest days (home): {missing_home:.2%}, (away): {missing_away:.2%}")


def train_and_validate(
    df: pd.DataFrame,
    y_all: pd.Series,
    valid_ratio: float = VALID_RATIO,
) -> tuple[dict, pd.DataFrame, np.ndarray, np.ndarray, float, float]:
    """
    Time-based split → baseline (mean) vs PoissonRegressor → trả metric + model artifacts.

    Returns:
        metrics_partial, X_all, train_idx, valid_idx, pred_upper, baseline_mean
    """
    train_idx, valid_idx = time_split_by_match_date(df, valid_ratio=valid_ratio)

    # Chỉ dùng train fold để tính impute + league map → tránh leakage
    rest_fill_valid = rest_days_impute_values(df, train_idx)
    league_map_valid, global_mean_valid = league_goal_encoding(df, y_all, train_idx)

    X_all = build_features(
        df,
        rest_days_fill=rest_fill_valid,
        league_map=league_map_valid,
        global_mean=global_mean_valid,
    )

    X_train, y_train = X_all.iloc[train_idx], y_all.iloc[train_idx]
    X_valid, y_valid = X_all.iloc[valid_idx], y_all.iloc[valid_idx]

    # Ngưỡng clip = percentile 99 của target trên train
    pred_upper = float(np.quantile(y_train.to_numpy(), 0.99))

    # Baseline: mọi trận valid đều dự đoán = trung bình train
    baseline_mean = float(y_train.mean())
    baseline_pred = np.full(shape=len(y_valid), fill_value=baseline_mean, dtype="float32")

    # Pipeline: chuẩn hóa feature → Poisson regression (phù hợp count data)
    valid_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    valid_model.fit(X_train, y_train)
    pred_valid = clip_predictions(valid_model.predict(X_valid), pred_upper)

    poisson_mae = float(mean_absolute_error(y_valid, pred_valid))
    poisson_rmse = _rmse(y_valid, pred_valid)
    poisson_r2 = float(r2_score(y_valid, pred_valid))
    baseline_mae = float(mean_absolute_error(y_valid, baseline_pred))
    baseline_rmse = _rmse(y_valid, baseline_pred)

    print(f"n_train={len(X_train)}, n_valid={len(X_valid)}, n_features={X_all.shape[1]}")
    print(f"Baseline MAE: {baseline_mae:.4f} | RMSE: {baseline_rmse:.4f}")
    print(f"Poisson   MAE: {poisson_mae:.4f} | RMSE: {poisson_rmse:.4f} | R²: {poisson_r2:.4f}")

    partial = {
        "poisson_mae": poisson_mae,
        "poisson_rmse": poisson_rmse,
        "poisson_r2": poisson_r2,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "baseline_mean_total_goals": baseline_mean,
        "pred_clip_upper_p99_train": pred_upper,
    }
    return partial, X_all, train_idx, valid_idx, pred_upper, baseline_mean


def refit_and_predict(
    df: pd.DataFrame,
    y_all: pd.Series,
    test_df: pd.DataFrame,
    pred_upper_full: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float], float, pd.DataFrame]:
    """
    Train lại trên toàn bộ labeled train → predict test.csv.

    Returns:
        out (preds_test), rest_fill_full, pred_upper_full, X_full
    """
    rest_fill_full = rest_days_impute_values(df)
    league_map_full, global_mean_full = league_goal_encoding(df, y_all)
    X_full = build_features(
        df,
        rest_days_fill=rest_fill_full,
        league_map=league_map_full,
        global_mean=global_mean_full,
    )
    y_full = y_all.to_numpy()
    if pred_upper_full is None:
        pred_upper_full = float(np.quantile(y_full, 0.99))

    submit_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    submit_model.fit(X_full, y_full)

    X_test = build_features(
        test_df,
        rest_days_fill=rest_fill_full,
        league_map=league_map_full,
        global_mean=global_mean_full,
    )
    pred_test = clip_predictions(submit_model.predict(X_test), pred_upper_full)

    out = pd.DataFrame({"id": test_df["id"].astype("int64"), "total_goals_pred": pred_test})
    return out, rest_fill_full, pred_upper_full, X_full


def save_metrics(
    *,
    X_all: pd.DataFrame,
    X_train_len: int,
    X_valid_len: int,
    X_full_len: int,
    rest_fill_full: dict[str, float],
    pred_upper: float,
    pred_upper_full: float,
    partial: dict,
) -> None:
    """Ghi metrics.json — schema giống notebook section 7."""
    metrics = {
        "n_train": int(X_train_len),
        "n_valid": int(X_valid_len),
        "n_full_train": int(X_full_len),
        "n_features": int(X_all.shape[1]),
        "features": list(X_all.columns),
        "model": "poisson",
        "league_encoding": "mean_on_train",
        "pred_clip_upper_p99_train": pred_upper,
        "pred_clip_upper_p99_full": pred_upper_full,
        "rest_days_impute_median": rest_fill_full,
        "baseline_mean_total_goals": partial["baseline_mean_total_goals"],
        "baseline_mae": partial["baseline_mae"],
        "baseline_rmse": partial["baseline_rmse"],
        "poisson_mae": partial["poisson_mae"],
        "poisson_rmse": partial["poisson_rmse"],
        "poisson_r2": partial["poisson_r2"],
        "notes": [
            "PoissonRegressor matches the count-data nature of total goals; predictions always >= 0.",
            "Predictions clipped to [0, p99(total_goals)] to cap rare blowout scores.",
            "Dropped win_rate/draw_rate/points_per_game: irrelevant to goal counts.",
            "league_id added via mean-encoding (mean total_goals per league, computed on train to avoid leakage).",
            "Time-based validation split by match_date (last 20% as valid).",
            "Test predictions use Poisson model refit on full labeled train.",
        ],
    }
    path = OUT_DIR / "metrics.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path}")


def main() -> None:
    """Pipeline end-to-end: load → EDA → validate → refit → ghi output."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("DATA_DIR:", DATA_DIR.resolve())
    print("OUT_DIR:", OUT_DIR.resolve())

    # --- Section 2: Load data ---
    df, y_all, test_df = load_data()
    print("Labeled train rows:", len(df))
    print("Test rows:", len(test_df))
    print("total_goals — mean:", round(float(y_all.mean()), 3), "std:", round(float(y_all.std()), 3))
    print("Date range:", df["match_date"].min(), "->", df["match_date"].max())

    # --- Section 4: EDA ---
    run_eda(df, y_all, OUT_DIR / "eda_total_goals.png")

    # --- Section 5: Train & validate ---
    partial, X_all, train_idx, valid_idx, pred_upper, _ = train_and_validate(df, y_all)

    # --- Section 6: Full refit & predict test ---
    out, rest_fill_full, pred_upper_full, X_full = refit_and_predict(df, y_all, test_df)
    preds_path = OUT_DIR / "preds_test.csv"
    out.to_csv(preds_path, index=False)
    print(f"Saved: {preds_path}")
    print("Rows:", len(out), "(expected:", len(test_df), ")")
    print(out.head())

    # --- Section 7: Save metrics ---
    save_metrics(
        X_all=X_all,
        X_train_len=len(train_idx),
        X_valid_len=len(valid_idx),
        X_full_len=len(X_full),
        rest_fill_full=rest_fill_full,
        pred_upper=pred_upper,
        pred_upper_full=pred_upper_full,
        partial=partial,
    )

    # --- Section 8: Summary ---
    print("=== Total Goals Poisson Regression ===")
    print(f"Valid MAE  -> Poisson: {partial['poisson_mae']:.4f} | Baseline: {partial['baseline_mae']:.4f}")
    print(f"Valid RMSE -> Poisson: {partial['poisson_rmse']:.4f} | Baseline: {partial['baseline_rmse']:.4f}")
    print(f"Valid R²   -> Poisson: {partial['poisson_r2']:.4f}")
    print()
    print("Output files:")
    print(" -", OUT_DIR / "metrics.json")
    print(" -", OUT_DIR / "preds_test.csv")
    print(" -", OUT_DIR / "eda_total_goals.png")
    print()
    print("Preview predictions:")
    print(out.describe())


if __name__ == "__main__":
    main()
