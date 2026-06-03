import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "dataset"
OUT_DIR = ROOT / "outputs"

_SCORE_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")

STAT_BASES = (
    "avg_goals_for",
    "avg_goals_against",
    "avg_goal_diff",
    "win_rate",
    "draw_rate",
    "points_per_game",
    "hist_play_home_rate",
    "hist_cup_rate",
    "days_since_last",
)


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


def _form_rates_from_history(df, g_cols, og_cols):
    gd_slots = df[g_cols].astype("float32").values - df[og_cols].astype("float32").values
    valid_games = (~np.isnan(gd_slots)).sum(axis=1).astype("float32")
    valid_games = np.maximum(valid_games, 1.0)
    wins = ((gd_slots > 0) & ~np.isnan(gd_slots)).sum(axis=1).astype("float32")
    draws = ((gd_slots == 0) & ~np.isnan(gd_slots)).sum(axis=1).astype("float32")
    win_rate = wins / valid_games
    draw_rate = draws / valid_games
    points_per_game = (wins * 3.0 + draws) / valid_games
    return win_rate, draw_rate, points_per_game


def _build_side_stats(df, rest_days_fill=None):
    side = {}
    side["is_cup"] = pd.to_numeric(df.get("is_cup", 0), errors="coerce").fillna(0).astype("int8")

    for which in ("home", "away"):
        g_cols = _cols(f"{which}_team_history", "goal")
        og_cols = _cols(f"{which}_team_history", "opponent_goal")

        side[f"{which}_avg_goals_for"] = _safe_mean(df, g_cols)
        side[f"{which}_avg_goals_against"] = _safe_mean(df, og_cols)
        side[f"{which}_avg_goal_diff"] = side[f"{which}_avg_goals_for"] - side[f"{which}_avg_goals_against"]

        win_rate, draw_rate, points_per_game = _form_rates_from_history(df, g_cols, og_cols)
        side[f"{which}_win_rate"] = win_rate
        side[f"{which}_draw_rate"] = draw_rate
        side[f"{which}_points_per_game"] = points_per_game

        hp_cols = _cols(f"{which}_team_history", "is_play_home")
        hc_cols = _cols(f"{which}_team_history", "is_cup")
        side[f"{which}_hist_play_home_rate"] = _safe_mean(df, hp_cols)
        side[f"{which}_hist_cup_rate"] = _safe_mean(df, hc_cols)

        raw_days = _days_since_last_match(df, which)
        side[f"{which}_missing_rest_days"] = raw_days.isna().astype("int8")
        fill = rest_days_fill[which] if rest_days_fill else float(raw_days.median(skipna=True) or 7.0)
        side[f"{which}_days_since_last"] = raw_days.fillna(fill).astype("float32")

    return side


def build_features(df, rest_days_fill=None):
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

    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def time_split_by_match_date(df, valid_ratio=0.2):
    dt = pd.to_datetime(df["match_date"], errors="coerce")
    order = np.argsort(dt.values.astype("datetime64[ns]"))
    n = len(df)
    n_valid = int(n * valid_ratio)
    valid_idx = order[-n_valid:]
    train_idx = order[:-n_valid]
    return train_idx, valid_idx


def parse_total_goals(score):
    m = _SCORE_RE.match(str(score))
    if not m:
        return np.nan
    return int(m.group(1)) + int(m.group(2))


def _rmse(y_true, y_pred):
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def clip_predictions(pred, upper_bound):
    return np.clip(pred.astype("float32"), 0.0, float(upper_bound))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv", low_memory=False)
    scores = pd.read_csv(DATA_DIR / "train_target_and_scores.csv", low_memory=False)[["id", "score"]]
    scores["total_goals"] = scores["score"].map(parse_total_goals)

    df = train.merge(scores[["id", "total_goals"]], on="id", how="inner")
    df = df.dropna(subset=["total_goals"])

    train_idx, valid_idx = time_split_by_match_date(df, valid_ratio=0.2)
    rest_fill_valid = rest_days_impute_values(df, train_idx)

    X_all = build_features(df, rest_days_fill=rest_fill_valid)
    y_all = df["total_goals"].astype("float32")

    X_train, y_train = X_all.iloc[train_idx], y_all.iloc[train_idx]
    X_valid, y_valid = X_all.iloc[valid_idx], y_all.iloc[valid_idx]

    pred_upper = float(np.quantile(y_train.to_numpy(), 0.99))

    baseline_mean = float(y_train.mean())
    baseline_pred = np.full(shape=len(y_valid), fill_value=baseline_mean, dtype="float32")

    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(X_train, y_train)

    pred_valid = model.predict(X_valid).astype("float32")
    pred_valid_clip = clip_predictions(pred_valid, pred_upper)

    rest_fill_full = rest_days_impute_values(df)
    X_full = build_features(df, rest_days_fill=rest_fill_full)
    y_full = y_all.to_numpy()
    pred_upper_full = float(np.quantile(y_full, 0.99))

    submit_model = make_pipeline(StandardScaler(), LinearRegression())
    submit_model.fit(X_full, y_full)

    metrics = {
        "n_train": int(len(X_train)),
        "n_valid": int(len(X_valid)),
        "n_full_train": int(len(X_full)),
        "n_features": int(X_all.shape[1]),
        "features": list(X_all.columns),
        "pred_clip_upper_p99_train": pred_upper,
        "pred_clip_upper_p99_full": pred_upper_full,
        "rest_days_impute_median": rest_fill_full,
        "baseline_mean_total_goals": baseline_mean,
        "baseline_mae": float(mean_absolute_error(y_valid, baseline_pred)),
        "baseline_rmse": _rmse(y_valid, baseline_pred),
        "lr_mae_raw": float(mean_absolute_error(y_valid, pred_valid)),
        "lr_rmse_raw": _rmse(y_valid, pred_valid),
        "lr_r2_raw": float(r2_score(y_valid, pred_valid)),
        "lr_mae": float(mean_absolute_error(y_valid, pred_valid_clip)),
        "lr_rmse": _rmse(y_valid, pred_valid_clip),
        "lr_r2": float(r2_score(y_valid, pred_valid_clip)),
        "notes": [
            "LinearRegression baseline; predictions clipped to [0, p99(total_goals on train split)].",
            "Features: home/away averages + sum_avg_goals (no rating/coach/league_id).",
            "Time-based validation split by match_date (last 20% as valid).",
            "Test predictions use model refit on full labeled train.",
        ],
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    tdf = pd.read_csv(DATA_DIR / "test.csv", low_memory=False)
    X_test = build_features(tdf, rest_days_fill=rest_fill_full)
    pred = clip_predictions(submit_model.predict(X_test), pred_upper_full)
    out = pd.DataFrame({"id": tdf["id"].astype("int64"), "total_goals_pred": pred})
    out.to_csv(OUT_DIR / "preds_test.csv", index=False)

    print("Saved:", OUT_DIR / "metrics.json")
    print("Saved:", OUT_DIR / "preds_test.csv")
    print("Valid MAE:", metrics["lr_mae"], "Baseline MAE:", metrics["baseline_mae"])


if __name__ == "__main__":
    main()
