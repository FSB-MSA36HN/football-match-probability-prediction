import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "dataset"
OUT_DIR = ROOT / "outputs"

TARGET_CLASSES = ["away", "draw", "home"]

DIFF_BASES = (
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

    for base in DIFF_BASES:
        X[f"diff_{base}"] = (side[f"home_{base}"] - side[f"away_{base}"]).astype("float32")

    goal_diff_cols = [f"diff_{b}" for b in DIFF_BASES if b != "days_since_last"]
    X[goal_diff_cols] = X[goal_diff_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X["diff_days_since_last"] = X["diff_days_since_last"].replace([np.inf, -np.inf], np.nan)
    X["diff_days_since_last"] = X["diff_days_since_last"].fillna(0.0)

    return X


def time_split_by_match_date(df, valid_ratio=0.2):
    dt = pd.to_datetime(df["match_date"], errors="coerce")
    order = np.argsort(dt.values.astype("datetime64[ns]"))
    n = len(df)
    n_valid = int(n * valid_ratio)
    valid_idx = order[-n_valid:]
    train_idx = order[:-n_valid]
    return train_idx, valid_idx


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    df = pd.read_csv(train_path, low_memory=False)
    y_raw = df["target"].astype(str)

    train_idx, valid_idx = time_split_by_match_date(df, valid_ratio=0.2)
    rest_fill_valid = rest_days_impute_values(df, train_idx)

    X_all = build_features(df, rest_days_fill=rest_fill_valid)
    X_train = X_all.iloc[train_idx]
    X_valid = X_all.iloc[valid_idx]

    y_train = y_raw.iloc[train_idx].to_numpy()
    y_valid = y_raw.iloc[valid_idx].to_numpy()

    priors = pd.Series(y_train).value_counts(normalize=True)
    prior_vec = np.array([priors.get(c, 0.0) for c in TARGET_CLASSES], dtype="float64")
    prior_vec = prior_vec / prior_vec.sum()
    baseline_probs = np.tile(prior_vec, (len(y_valid), 1))
    baseline_logloss = float(log_loss(y_valid, baseline_probs, labels=TARGET_CLASSES))

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs"),
    )
    model.fit(X_train, y_train)
    valid_probs = model.predict_proba(X_valid)
    valid_logloss = float(log_loss(y_valid, valid_probs, labels=TARGET_CLASSES))

    rest_fill_full = rest_days_impute_values(df)
    X_full = build_features(df, rest_days_fill=rest_fill_full)
    y_full = y_raw.to_numpy()

    submit_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs"),
    )
    submit_model.fit(X_full, y_full)

    metrics = {
        "n_train": int(len(X_train)),
        "n_valid": int(len(X_valid)),
        "n_full_train": int(len(X_full)),
        "baseline_prior": {c: float(priors.get(c, 0.0)) for c in TARGET_CLASSES},
        "baseline_logloss": baseline_logloss,
        "lr_logloss": valid_logloss,
        "rest_days_impute_median": rest_fill_full,
        "features": list(X_all.columns),
        "notes": [
            "No rating features used (dropped all rating/opponent_rating columns).",
            "league_id removed; only is_cup, rest-day missing flags, and home-away diffs.",
            "Form rates normalized by count of non-null history matches (not fixed /10).",
            "Rest days: median impute from train; missing_rest_days flags kept.",
            "Validation split is time-based by match_date (last 20% as valid).",
            "Test predictions use model refit on full train.csv.",
        ],
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    tdf = pd.read_csv(test_path, low_memory=False)
    X_test = build_features(tdf, rest_days_fill=rest_fill_full)
    probs = submit_model.predict_proba(X_test)
    preds = pd.DataFrame(probs, columns=TARGET_CLASSES)
    preds.insert(0, "id", tdf["id"].astype("int64").to_list())
    preds.to_csv(OUT_DIR / "preds_test.csv", index=False)

    print("Saved:", OUT_DIR / "metrics.json")
    print("Saved:", OUT_DIR / "preds_test.csv")
    print("Valid logloss:", valid_logloss, "Baseline logloss:", baseline_logloss)


if __name__ == "__main__":
    main()
