import json
import re
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "dataset"
OUT_DIR = ROOT / "outputs"

_SCORE_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")
CLASS_ORDER = ("home", "draw", "away")
CLASS_TO_IDX = {label: idx for idx, label in enumerate(CLASS_ORDER)}

STAT_BASES = (
    "avg_goals_for",
    "avg_goals_against",
    "avg_goal_diff",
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

    # league_id: giải nào hay nhiều/ít bàn thắng (giải nhỏ thường nhiều bàn hơn).
    if league_map is not None:
        fallback = global_mean if global_mean is not None else 0.0
        X["league_goal_rate"] = (
            df["league_id"].map(league_map).fillna(fallback).astype("float32")
        )

    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def time_split_by_match_date(df, valid_ratio=0.2):
    dt = pd.to_datetime(df["match_date"], errors="coerce")
    order = np.argsort(dt.values.astype("datetime64[ns]"))
    n = len(df)
    n_valid = int(n * valid_ratio)
    valid_idx = order[-n_valid:]
    train_idx = order[:-n_valid]
    return train_idx, valid_idx


def parse_score(score):
    m = _SCORE_RE.match(str(score))
    if not m:
        return np.nan, np.nan
    return int(m.group(1)), int(m.group(2))


def parse_total_goals(score):
    home_goals, away_goals = parse_score(score)
    if np.isnan(home_goals):
        return np.nan
    return home_goals + away_goals


def target_to_label_idx(target):
    return target.map(CLASS_TO_IDX)


def _poisson_pmf(k, lam):
    return float(np.exp(-lam) * (lam**k) / factorial(k))


def poisson_wdl_probs(lam_home, lam_away, max_goals=10):
    """Independent Poisson score model -> P(home win), P(draw), P(away win)."""
    lam_home = np.asarray(lam_home, dtype="float64")
    lam_away = np.asarray(lam_away, dtype="float64")
    n = len(lam_home)
    probs = np.zeros((n, len(CLASS_ORDER)), dtype="float64")

    for i in range(n):
        lh, la = max(float(lam_home[i]), 1e-6), max(float(lam_away[i]), 1e-6)
        p_home = p_draw = p_away = 0.0
        for h in range(max_goals + 1):
            ph = _poisson_pmf(h, lh)
            for a in range(max_goals + 1):
                p = ph * _poisson_pmf(a, la)
                if h > a:
                    p_home += p
                elif h == a:
                    p_draw += p
                else:
                    p_away += p
        row = np.array([p_home, p_draw, p_away], dtype="float64")
        row_sum = row.sum()
        probs[i] = row / row_sum if row_sum > 0 else np.array([1 / 3, 1 / 3, 1 / 3])

    return probs


def compute_wdl_metrics(y_true_idx, prob_matrix, label="model"):
    y_true_idx = np.asarray(y_true_idx, dtype="int64")
    prob_matrix = np.asarray(prob_matrix, dtype="float64")
    prob_matrix = np.clip(prob_matrix, 1e-15, 1.0)
    prob_matrix = prob_matrix / prob_matrix.sum(axis=1, keepdims=True)

    y_pred_idx = prob_matrix.argmax(axis=1)
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=[0, 1, 2])
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_idx, y_pred_idx, labels=[0, 1, 2], zero_division=0
    )

    per_class = {}
    for idx, cls in enumerate(CLASS_ORDER):
        per_class[cls] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }

    return {
        "label": label,
        "accuracy": float(accuracy_score(y_true_idx, y_pred_idx)),
        "log_loss": float(log_loss(y_true_idx, prob_matrix, labels=[0, 1, 2])),
        "confusion_matrix": {
            "labels": list(CLASS_ORDER),
            "matrix": cm.tolist(),
        },
        "per_class": per_class,
        "predicted_class_rate": {
            cls: float((y_pred_idx == idx).mean()) for idx, cls in enumerate(CLASS_ORDER)
        },
    }


def _rmse(y_true, y_pred):
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def clip_predictions(pred, upper_bound):
    return np.clip(pred.astype("float32"), 0.0, float(upper_bound))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv", low_memory=False)
    scores = pd.read_csv(DATA_DIR / "train_target_and_scores.csv", low_memory=False)[["id", "score"]]
    scores["total_goals"] = scores["score"].map(parse_total_goals)
    parsed = scores["score"].map(parse_score)
    scores["home_goals"] = parsed.map(lambda x: x[0])
    scores["away_goals"] = parsed.map(lambda x: x[1])

    df = train.merge(scores[["id", "total_goals", "home_goals", "away_goals"]], on="id", how="inner")
    df = df.dropna(subset=["total_goals", "home_goals", "away_goals", "target"])

    y_all = df["total_goals"].astype("float32")
    y_home_all = df["home_goals"].astype("float32")
    y_away_all = df["away_goals"].astype("float32")
    y_wdl_all = target_to_label_idx(df["target"])

    train_idx, valid_idx = time_split_by_match_date(df, valid_ratio=0.2)
    rest_fill_valid = rest_days_impute_values(df, train_idx)
    league_map_valid, global_mean_valid = league_goal_encoding(df, y_all, train_idx)

    X_all = build_features(
        df, rest_days_fill=rest_fill_valid, league_map=league_map_valid, global_mean=global_mean_valid
    )

    X_train, y_train = X_all.iloc[train_idx], y_all.iloc[train_idx]
    X_valid, y_valid = X_all.iloc[valid_idx], y_all.iloc[valid_idx]
    y_home_train, y_home_valid = y_home_all.iloc[train_idx], y_home_all.iloc[valid_idx]
    y_away_train, y_away_valid = y_away_all.iloc[train_idx], y_away_all.iloc[valid_idx]
    y_wdl_valid = y_wdl_all.iloc[valid_idx].to_numpy(dtype="int64")
    y_wdl_train = y_wdl_all.iloc[train_idx]

    pred_upper = float(np.quantile(y_train.to_numpy(), 0.99))

    baseline_mean = float(y_train.mean())
    baseline_pred = np.full(shape=len(y_valid), fill_value=baseline_mean, dtype="float32")

    valid_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    valid_model.fit(X_train, y_train)
    pred_valid = clip_predictions(valid_model.predict(X_valid), pred_upper)
    poisson_metrics = {
        "mae": float(mean_absolute_error(y_valid, pred_valid)),
        "rmse": _rmse(y_valid, pred_valid),
        "r2": float(r2_score(y_valid, pred_valid)),
    }

    # W/D/L: independent Poisson for home/away goals -> match outcome probabilities.
    home_clip = float(np.quantile(y_home_train.to_numpy(), 0.99))
    away_clip = float(np.quantile(y_away_train.to_numpy(), 0.99))

    home_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    away_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    home_model.fit(X_train, y_home_train)
    away_model.fit(X_train, y_away_train)

    lam_home_valid = clip_predictions(home_model.predict(X_valid), home_clip)
    lam_away_valid = clip_predictions(away_model.predict(X_valid), away_clip)
    wdl_probs = poisson_wdl_probs(lam_home_valid, lam_away_valid)

    train_prior = (
        pd.Series(y_wdl_train.to_numpy(dtype="int64"))
        .value_counts(normalize=True)
        .reindex([0, 1, 2], fill_value=0.0)
        .to_numpy(dtype="float64")
    )
    prior_probs = np.tile(train_prior, (len(y_wdl_valid), 1))
    majority_class = int(train_prior.argmax())

    wdl_metrics = {
        "validation_split": "time_based_last_20pct_by_match_date",
        "n_valid": int(len(y_wdl_valid)),
        "class_order": list(CLASS_ORDER),
        "primary_metric": "accuracy_and_per_class_f1",
        "secondary_metric": "log_loss",
        "note_log_loss_usage": (
            "Pipeline total_goals dùng MAE/RMSE/R², không dùng log-loss. "
            "Log-loss chỉ áp dụng cho W/D/L khi có xác suất 3 lớp (Poisson bivariate). "
            "Notebook football_match_probability_solution.ipynb dùng multi-class log-loss làm metric chính."
        ),
        "actual_class_rate": {
            cls: float((y_wdl_valid == idx).mean()) for idx, cls in enumerate(CLASS_ORDER)
        },
        "train_prior": {cls: float(train_prior[idx]) for idx, cls in enumerate(CLASS_ORDER)},
        "poisson_bivariate_wdl": compute_wdl_metrics(y_wdl_valid, wdl_probs, label="poisson_bivariate"),
        "baseline_train_prior": compute_wdl_metrics(y_wdl_valid, prior_probs, label="train_prior"),
        "baseline_majority_class": {
            **compute_wdl_metrics(
                y_wdl_valid,
                np.eye(len(CLASS_ORDER))[majority_class].reshape(1, -1).repeat(len(y_wdl_valid), axis=0),
                label=f"majority_{CLASS_ORDER[majority_class]}",
            ),
            "majority_class": CLASS_ORDER[majority_class],
        },
        "total_goals_poisson_on_valid": poisson_metrics,
    }
    (OUT_DIR / "wdl_metrics.json").write_text(
        json.dumps(wdl_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rest_fill_full = rest_days_impute_values(df)
    league_map_full, global_mean_full = league_goal_encoding(df, y_all)
    X_full = build_features(
        df, rest_days_fill=rest_fill_full, league_map=league_map_full, global_mean=global_mean_full
    )
    y_full = y_all.to_numpy()
    pred_upper_full = float(np.quantile(y_full, 0.99))

    # Poisson là model chính: khớp bản chất count data, dự đoán luôn >= 0.
    submit_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    submit_model.fit(X_full, y_full)

    metrics = {
        "n_train": int(len(X_train)),
        "n_valid": int(len(X_valid)),
        "n_full_train": int(len(X_full)),
        "n_features": int(X_all.shape[1]),
        "features": list(X_all.columns),
        "model": "poisson",
        "league_encoding": "mean_on_train",
        "pred_clip_upper_p99_train": pred_upper,
        "pred_clip_upper_p99_full": pred_upper_full,
        "rest_days_impute_median": rest_fill_full,
        "baseline_mean_total_goals": baseline_mean,
        "baseline_mae": float(mean_absolute_error(y_valid, baseline_pred)),
        "baseline_rmse": _rmse(y_valid, baseline_pred),
        "poisson_mae": poisson_metrics["mae"],
        "poisson_rmse": poisson_metrics["rmse"],
        "poisson_r2": poisson_metrics["r2"],
        "notes": [
            "PoissonRegressor matches the count-data nature of total goals; predictions always >= 0.",
            "Predictions clipped to [0, p99(total_goals)] to cap rare blowout scores.",
            "Dropped win_rate/draw_rate/points_per_game: irrelevant to goal counts.",
            "league_id added via mean-encoding (mean total_goals per league, computed on train to avoid leakage).",
            "Time-based validation split by match_date (last 20% as valid).",
            "Test predictions use Poisson model refit on full labeled train.",
        ],
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    tdf = pd.read_csv(DATA_DIR / "test.csv", low_memory=False)
    X_test = build_features(
        tdf, rest_days_fill=rest_fill_full, league_map=league_map_full, global_mean=global_mean_full
    )
    pred = clip_predictions(submit_model.predict(X_test), pred_upper_full)
    out = pd.DataFrame({"id": tdf["id"].astype("int64"), "total_goals_pred": pred})
    out.to_csv(OUT_DIR / "preds_test.csv", index=False)

    print("Saved:", OUT_DIR / "metrics.json")
    print("Saved:", OUT_DIR / "wdl_metrics.json")
    print("Saved:", OUT_DIR / "preds_test.csv")
    print(
        "Valid MAE -> Poisson:", round(poisson_metrics["mae"], 4),
        "| Baseline:", round(metrics["baseline_mae"], 4),
    )
    wdl = wdl_metrics["poisson_bivariate_wdl"]
    print(
        "Valid W/D/L -> Accuracy:", round(wdl["accuracy"], 4),
        "| Log-loss:", round(wdl["log_loss"], 4),
        "| F1 (home/draw/away):",
        round(wdl["per_class"]["home"]["f1"], 3),
        round(wdl["per_class"]["draw"]["f1"], 3),
        round(wdl["per_class"]["away"]["f1"], 3),
    )


if __name__ == "__main__":
    main()
