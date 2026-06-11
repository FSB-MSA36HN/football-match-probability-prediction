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

import json  # Ghi metrics.json dạng JSON
import re  # Regex parse cột score "2-1"
from pathlib import Path  # Đường dẫn file an toàn, không phụ thuộc OS

import matplotlib

# Agg = backend vẽ ảnh không cần màn hình — phù hợp chạy script/CI (khác plt.show() trên notebook)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # Vẽ histogram EDA
import numpy as np  # Tính toán số học (mảng, quantile, clip)
import pandas as pd  # Đọc CSV, merge bảng, xử lý feature
from sklearn.linear_model import PoissonRegressor  # Hồi quy Poisson — phù hợp count data (số bàn)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # Metric đánh giá
from sklearn.pipeline import make_pipeline  # Nối StandardScaler → PoissonRegressor
from sklearn.preprocessing import StandardScaler  # Chuẩn hóa feature về cùng scale

# ---------------------------------------------------------------------------
# Section 1 — Cấu hình (mirror notebook)
# ---------------------------------------------------------------------------
DATA_DIR = Path("dataset")  # Chứa train.csv, test.csv, train_target_and_scores.csv
OUT_DIR = Path("output")  # Ghi preds_test.csv, metrics.json, biểu đồ EDA
RANDOM_STATE = 42  # Giữ cho tương lai nếu thêm model có randomness
VALID_RATIO = 0.2  # 20% trận mới nhất = validation; 80% cũ nhất = train (time-based split)

# Pattern khớp score "2-1", " 3 - 0 " — group(1)=bàn nhà, group(2)=bàn khách
_SCORE_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")

# 6 loại thống kê × 2 đội (home/away) = 12 cột
# + sum_avg_goals_for/against (2) + league_goal_rate (1) + is_cup + missing_rest flags (3) = 18 features
STAT_BASES = (
    "avg_goals_for",  # Trung bình bàn ghi trong 10 trận gần nhất
    "avg_goals_against",  # Trung bình bàn thủng lưới
    "avg_goal_diff",  # Hiệu số = ghi - thủng
    "hist_play_home_rate",  # Tỷ lệ trận lịch sử được chơi trên sân nhà
    "hist_cup_rate",  # Tỷ lệ trận lịch sử thuộc cup
    "days_since_last",  # Số ngày nghỉ kể từ trận gần nhất
)


def parse_total_goals(score: object) -> float:
    """
    Chuyển chuỗi tỉ số '2-1' thành tổng bàn (3).

    Target (biến mục tiêu) của bài toán regression này là total_goals.
    """
    m = _SCORE_RE.match(str(score))  # Thử khớp regex; str() vì score có thể không phải string
    if not m:
        return np.nan  # Score lỗi format → bỏ dòng sau khi dropna
    # group(1) = bàn đội nhà, group(2) = bàn đội khách; cộng lại = tổng bàn trận
    return int(m.group(1)) + int(m.group(2))


def _cols(prefix: str, base: str, n: int = 10) -> list[str]:
    """Tạo tên 10 cột lịch sử, vd. home_team_history_goal_1 … home_team_history_goal_10."""
    return [f"{prefix}_{base}_{i}" for i in range(1, n + 1)]


def _safe_mean(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """
    Trung bình theo hàng (mỗi trận một giá trị), bỏ qua NaN.

    Ví dụ: trung bình 10 cột goal → phong độ ghi bàn gần đây của đội đó.
    """
    return df[cols].astype("float32").mean(axis=1, skipna=True)


def _days_since_last_match(df: pd.DataFrame, which: str) -> pd.Series:
    """
    Số ngày từ trận gần nhất (slot history_1) đến ngày trận hiện tại.

    which = 'home' hoặc 'away' — chọn cột lịch sử tương ứng.
    """
    match_dt = pd.to_datetime(df["match_date"], errors="coerce")  # Ngày trận đang dự đoán
    # Ngày trận gần nhất trong lịch sử (cột _1 = mới nhất trong 10 trận)
    last_dt = pd.to_datetime(df[f"{which}_team_history_match_date_1"], errors="coerce")
    # Chênh lệch giây → chia 86400 để ra số ngày
    delta = (match_dt - last_dt).dt.total_seconds() / (60 * 60 * 24)
    return delta.astype("float32")


def rest_days_impute_values(df: pd.DataFrame, row_idx: np.ndarray | None = None) -> dict[str, float]:
    """
    Tính median ngày nghỉ để điền khi thiếu lịch sử trận gần nhất.

    row_idx: nếu truyền train_idx → chỉ tính median trên train fold (tránh data leakage).
    """
    sub = df if row_idx is None else df.iloc[row_idx]  # Lọc subset khi validate
    values: dict[str, float] = {}
    for which in ("home", "away"):
        raw = _days_since_last_match(sub, which)
        med = float(raw.median(skipna=True))  # Median ổn định hơn mean khi có outlier
        # Nếu toàn NaN (không có lịch sử) → fallback 7 ngày (một tuần nghỉ hợp lý)
        values[which] = med if np.isfinite(med) else 7.0
    return values


def _build_side_stats(df: pd.DataFrame, rest_days_fill: dict[str, float] | None = None) -> dict:
    """
    Tính thống kê phong độ 10 trận gần nhất cho đội nhà và đội khách.

    Trả về dict trung gian — build_features() sẽ ghép thành ma trận X.
    """
    side: dict = {}
    # is_cup: 1 = trận cup, 0 = league — cup thường có nhịp bàn khác league
    side["is_cup"] = pd.to_numeric(df.get("is_cup", 0), errors="coerce").fillna(0).astype("int8")

    for which in ("home", "away"):
        # 10 cột bàn ghi và bàn thủng lưới trong lịch sử
        g_cols = _cols(f"{which}_team_history", "goal")
        og_cols = _cols(f"{which}_team_history", "opponent_goal")

        side[f"{which}_avg_goals_for"] = _safe_mean(df, g_cols)
        side[f"{which}_avg_goals_against"] = _safe_mean(df, og_cols)
        # Hiệu số: đội tấn công mạnh + phòng thủ yếu → diff cao
        side[f"{which}_avg_goal_diff"] = side[f"{which}_avg_goals_for"] - side[f"{which}_avg_goals_against"]

        hp_cols = _cols(f"{which}_team_history", "is_play_home")
        hc_cols = _cols(f"{which}_team_history", "is_cup")
        side[f"{which}_hist_play_home_rate"] = _safe_mean(df, hp_cols)
        side[f"{which}_hist_cup_rate"] = _safe_mean(df, hc_cols)

        raw_days = _days_since_last_match(df, which)
        # Flag 1 nếu không tính được ngày nghỉ (thiếu history) — model học pattern thiếu data
        side[f"{which}_missing_rest_days"] = raw_days.isna().astype("int8")
        # Điền NaN bằng median đã tính từ train (hoặc median toàn bộ nếu refit full)
        fill = rest_days_fill[which] if rest_days_fill else float(raw_days.median(skipna=True) or 7.0)
        side[f"{which}_days_since_last"] = raw_days.fillna(fill).astype("float32")

    return side


def league_goal_encoding(
    df: pd.DataFrame,
    y: pd.Series,
    row_idx: np.ndarray | None = None,
) -> tuple[dict, float]:
    """
    Mean-encoding: mỗi league_id → trung bình total_goals trên tập con.

    Leakage: KHÔNG được tính map trên valid/test khi đánh giá — chỉ train_idx.
    League chưa thấy khi train → fallback global_mean ở build_features().
    """
    sub = df if row_idx is None else df.iloc[row_idx]
    y_sub = y if row_idx is None else y.iloc[row_idx]
    global_mean = float(y_sub.mean())  # Trung bình toàn tập con — dùng khi league lạ
    # groupby league_id: mỗi giải một mức bàn trung bình (Premier League vs giải hạng thấp)
    league_map = y_sub.groupby(sub["league_id"].values).mean().astype("float32").to_dict()
    return league_map, global_mean


def build_features(
    df: pd.DataFrame,
    rest_days_fill: dict[str, float] | None = None,
    league_map: dict | None = None,
    global_mean: float | None = None,
) -> pd.DataFrame:
    """
    Ghép 18 features số từ metadata trận + lịch sử 10 trận mỗi đội.

    Mỗi hàng = một trận; mỗi cột = một đặc trưng đầu vào cho model.
    """
    side = _build_side_stats(df, rest_days_fill)

    X = pd.DataFrame(index=df.index)  # Khung rỗng, cùng index với df gốc
    X["is_cup"] = side["is_cup"]
    X["home_missing_rest_days"] = side["home_missing_rest_days"]
    X["away_missing_rest_days"] = side["away_missing_rest_days"]

    # 6 stat × 2 đội = 12 cột home_* và away_*
    for base in STAT_BASES:
        X[f"home_{base}"] = side[f"home_{base}"].astype("float32")
        X[f"away_{base}"] = side[f"away_{base}"].astype("float32")

    # Feature tổng hợp: hai hàng công mạnh → sum_avg_goals_for cao → thường nhiều bàn
    X["sum_avg_goals_for"] = (side["home_avg_goals_for"] + side["away_avg_goals_for"]).astype("float32")
    X["sum_avg_goals_against"] = (
        side["home_avg_goals_against"] + side["away_avg_goals_against"]
    ).astype("float32")

    if league_map is not None:
        fallback = global_mean if global_mean is not None else 0.0
        # map league_id → mean goals; fillna cho giải chưa có trong train fold
        X["league_goal_rate"] = df["league_id"].map(league_map).fillna(fallback).astype("float32")

    # Thay inf/NaN bằng 0 — PoissonRegressor không chấp nhận giá trị lỗi
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def time_split_by_match_date(df: pd.DataFrame, valid_ratio: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """
    Chia train/valid theo thời gian — KHÔNG shuffle random.

    Mô phỏng thực tế: dùng quá khứ dự đoán tương lai gần.
    Shuffle random sẽ cho valid "nhìn thấy" trận cũ hơn train → metric ảo.
    """
    dt = pd.to_datetime(df["match_date"], errors="coerce")
    order = np.argsort(dt.values.astype("datetime64[ns]"))  # Chỉ số sắp theo ngày tăng dần
    n = len(df)
    n_valid = int(n * valid_ratio)  # 20% cuối
    valid_idx = order[-n_valid:]  # Trận mới nhất
    train_idx = order[:-n_valid]  # Trận cũ hơn
    return train_idx, valid_idx


def _rmse(y_true, y_pred) -> float:
    """RMSE — phạt nặng sai số lớn hơn MAE (bình phương rồi căn)."""
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def clip_predictions(pred: np.ndarray, upper_bound: float) -> np.ndarray:
    """
    Cắt dự đoán trong [0, p99(train)].

    Poisson có thể dự đoán rất cao cho outlier; clip giữ pred trong vùng hợp lý (~0–8 bàn).
    """
    return np.clip(pred.astype("float32"), 0.0, float(upper_bound))


def load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Section 2 — Đọc CSV, merge target, trả về (df_train_labeled, y_all, test_df).

    test_df không có score — chỉ có feature để predict.
    """
    train = pd.read_csv(DATA_DIR / "train.csv", low_memory=False)
    scores = pd.read_csv(DATA_DIR / "train_target_and_scores.csv", low_memory=False)[["id", "score"]]
    scores["total_goals"] = scores["score"].map(parse_total_goals)  # Tạo cột target

    # inner merge: chỉ giữ trận có id khớp VÀ parse được score
    df = train.merge(scores[["id", "total_goals"]], on="id", how="inner")
    df = df.dropna(subset=["total_goals"])  # Loại score không parse được
    y_all = df["total_goals"].astype("float32")  # Series target — float32 tiết kiệm RAM

    test_df = pd.read_csv(DATA_DIR / "test.csv", low_memory=False)
    return df, y_all, test_df


def run_eda(df: pd.DataFrame, y_all: pd.Series, out_path: Path) -> None:
    """
    Section 4 — EDA: histogram phân phối target + tỷ lệ thiếu lịch sử.

    EDA = khám phá dữ liệu trước khi train — xác nhận target lệch phải, mode ~2–3 bàn.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))  # 1 hàng, 2 biểu đồ

    # Histogram: trục X = tổng bàn, trục Y = số trận
    axes[0].hist(y_all, bins=range(0, 12), edgecolor="black", alpha=0.7)
    axes[0].set_title("Phân phối total_goals")
    axes[0].set_xlabel("Tổng bàn")
    axes[0].set_ylabel("Số trận")

    # Tỷ lệ trận thiếu ngày trận history_1 (không tính được ngày nghỉ)
    missing_home = df["home_team_history_match_date_1"].isna().mean()
    missing_away = df["away_team_history_match_date_1"].isna().mean()
    axes[1].bar(["home_history", "away_history"], [missing_home, missing_away])
    axes[1].set_title("Tỷ lệ thiếu lịch sử trận gần nhất")
    axes[1].set_ylabel("Missing rate")

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)  # Lưu file thay plt.show() — chạy được trên server
    plt.close(fig)
    print(f"EDA saved: {out_path}")
    print(f"Missing rest days (home): {missing_home:.2%}, (away): {missing_away:.2%}")


def train_and_validate(
    df: pd.DataFrame,
    y_all: pd.Series,
    valid_ratio: float = VALID_RATIO,
) -> tuple[dict, pd.DataFrame, np.ndarray, np.ndarray, float, float]:
    """
    Section 5 — Time split → baseline (mean) vs PoissonRegressor → metric trên valid.

    Baseline = mọi trận valid dự đoán cùng một số (mean train) — sàn tối thiểu để so sánh.
    """
    train_idx, valid_idx = time_split_by_match_date(df, valid_ratio=valid_ratio)

    # --- Tránh leakage: encoding/impute CHỈ học từ train fold ---
    rest_fill_valid = rest_days_impute_values(df, train_idx)
    league_map_valid, global_mean_valid = league_goal_encoding(df, y_all, train_idx)

    X_all = build_features(
        df,
        rest_days_fill=rest_fill_valid,
        league_map=league_map_valid,
        global_mean=global_mean_valid,
    )

    # .iloc[train_idx] — chọn hàng theo chỉ số numpy (không phải label index)
    X_train, y_train = X_all.iloc[train_idx], y_all.iloc[train_idx]
    X_valid, y_valid = X_all.iloc[valid_idx], y_all.iloc[valid_idx]

    # p99 = percentile 99 — 99% trận train có total_goals <= ngưỡng này (~8 bàn)
    pred_upper = float(np.quantile(y_train.to_numpy(), 0.99))

    # Baseline: vector toàn giá trị mean — không dùng feature
    baseline_mean = float(y_train.mean())
    baseline_pred = np.full(shape=len(y_valid), fill_value=baseline_mean, dtype="float32")

    # Pipeline 2 bước: (1) StandardScaler đưa feature về mean=0 std=1
    # (2) PoissonRegressor học trọng số — phù hợp count data, output >= 0
    valid_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    valid_model.fit(X_train, y_train)  # Học trên train fold
    pred_valid = clip_predictions(valid_model.predict(X_valid), pred_upper)

    # MAE = trung bình |thực tế - dự đoán| — dễ hiểu: sai trung bình bao nhiêu bàn/trận
    poisson_mae = float(mean_absolute_error(y_valid, pred_valid))
    poisson_rmse = _rmse(y_valid, pred_valid)
    poisson_r2 = float(r2_score(y_valid, pred_valid))  # R² thấp (~0.05) là bình thường với bóng đá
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
    Section 6 — Train lại trên TOÀN BỘ labeled train → predict test.csv để nộp.

    Khác bước validate: encoding/impute học từ full train (không còn valid fold).
    """
    rest_fill_full = rest_days_impute_values(df)  # Median trên toàn bộ train
    league_map_full, global_mean_full = league_goal_encoding(df, y_all)  # Map trên full train
    X_full = build_features(
        df,
        rest_days_fill=rest_fill_full,
        league_map=league_map_full,
        global_mean=global_mean_full,
    )
    y_full = y_all.to_numpy()
    if pred_upper_full is None:
        pred_upper_full = float(np.quantile(y_full, 0.99))  # Ngưỡng clip từ full train

    submit_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    submit_model.fit(X_full, y_full)  # Học tối đa dữ liệu trước khi predict test

    # build_features cho test — dùng CÙNG rest_fill và league_map từ train (không leakage)
    X_test = build_features(
        test_df,
        rest_days_fill=rest_fill_full,
        league_map=league_map_full,
        global_mean=global_mean_full,
    )
    pred_test = clip_predictions(submit_model.predict(X_test), pred_upper_full)

    # Format nộp: id + total_goals_pred (float >= 0)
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
    """Section 7 — Ghi metrics.json (schema giống notebook)."""
    metrics = {
        "n_train": int(X_train_len),
        "n_valid": int(X_valid_len),
        "n_full_train": int(X_full_len),
        "n_features": int(X_all.shape[1]),
        "features": list(X_all.columns),  # Tên 18 cột feature — để audit/reproduce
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
    """Pipeline end-to-end — mirror 8 section notebook (bỏ cell cài pip)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("DATA_DIR:", DATA_DIR.resolve())
    print("OUT_DIR:", OUT_DIR.resolve())

    # --- Section 2: Load data ---
    df, y_all, test_df = load_data()
    print("Labeled train rows:", len(df))
    print("Test rows:", len(test_df))
    print("total_goals — mean:", round(float(y_all.mean()), 3), "std:", round(float(y_all.std()), 3))
    print("Date range:", df["match_date"].min(), "->", df["match_date"].max())

    # --- Section 4: EDA (section 3 = feature functions ở trên) ---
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
