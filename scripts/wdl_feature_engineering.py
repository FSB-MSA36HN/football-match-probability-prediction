"""Tabular feature engineering for W/D/L bonus task (extracted from football_match_probability_solution.ipynb)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def safe_to_datetime(series):
    return pd.to_datetime(series, errors="coerce")


def safe_bool_to_float(series):
    mapping = {
        True: 1.0,
        False: 0.0,
        "true": 1.0,
        "false": 0.0,
        "True": 1.0,
        "False": 0.0,
        "TRUE": 1.0,
        "FALSE": 0.0,
        "1": 1.0,
        "0": 0.0,
        1: 1.0,
        0: 0.0,
        1.0: 1.0,
        0.0: 0.0,
    }
    return series.map(mapping).astype("float32")


def window_cols(side, attribute, window):
    return [f"{side}_team_history_{attribute}_{idx}" for idx in range(1, window + 1)]


def rowwise_nanmean(frame):
    return frame.mean(axis=1, skipna=True).astype("float32")


def rowwise_nansum(frame):
    return frame.sum(axis=1, skipna=True).astype("float32")


def make_team_history_features(df, side):
    assert side in ["home", "away"]
    out = pd.DataFrame(index=df.index)
    current_date = df["match_date_dt"]
    current_league = df["league_id"]
    current_coach = df[f"{side}_team_coach_id"]

    goals = df[window_cols(side, "goal", 10)].apply(pd.to_numeric, errors="coerce")
    opp_goals = df[window_cols(side, "opponent_goal", 10)].apply(pd.to_numeric, errors="coerce")
    ratings = df[window_cols(side, "rating", 10)].apply(pd.to_numeric, errors="coerce")
    opp_ratings = df[window_cols(side, "opponent_rating", 10)].apply(pd.to_numeric, errors="coerce")
    is_play_home = df[window_cols(side, "is_play_home", 10)].apply(safe_bool_to_float)
    is_cup_hist = df[window_cols(side, "is_cup", 10)].apply(safe_bool_to_float)
    league_hist = df[window_cols(side, "league_id", 10)].apply(pd.to_numeric, errors="coerce")
    coach_hist = df[window_cols(side, "coach", 10)]

    goal_diff = goals.to_numpy(dtype="float64") - opp_goals.to_numpy(dtype="float64")
    goal_diff = pd.DataFrame(goal_diff, index=df.index, columns=[f"gd_{i}" for i in range(1, 11)])
    win = (goal_diff > 0).astype("float32").where(goal_diff.notna())
    draw = (goal_diff == 0).astype("float32").where(goal_diff.notna())
    loss = (goal_diff < 0).astype("float32").where(goal_diff.notna())
    points = (win * 3.0 + draw).astype("float32")
    rating_diff = pd.DataFrame(
        ratings.to_numpy(dtype="float64") - opp_ratings.to_numpy(dtype="float64"),
        index=df.index,
    )

    out[f"{side}_history_available_count_goal"] = goals.notna().sum(axis=1).astype("float32")
    out[f"{side}_history_available_count_rating"] = ratings.notna().sum(axis=1).astype("float32")
    out[f"{side}_history_available_count_coach"] = coach_hist.notna().sum(axis=1).astype("float32")
    out[f"{side}_missing_history_rate_goal"] = 1.0 - out[f"{side}_history_available_count_goal"] / 10.0
    out[f"{side}_missing_history_rate_rating"] = 1.0 - out[f"{side}_history_available_count_rating"] / 10.0

    for window in [3, 5, 10]:
        idx = list(range(window))
        out[f"{side}_points_sum_{window}"] = rowwise_nansum(points.iloc[:, idx])
        out[f"{side}_points_avg_{window}"] = rowwise_nanmean(points.iloc[:, idx])
        out[f"{side}_win_rate_{window}"] = rowwise_nanmean(win.iloc[:, idx])
        out[f"{side}_draw_rate_{window}"] = rowwise_nanmean(draw.iloc[:, idx])
        out[f"{side}_loss_rate_{window}"] = rowwise_nanmean(loss.iloc[:, idx])
        out[f"{side}_goals_avg_{window}"] = rowwise_nanmean(goals.iloc[:, idx])
        out[f"{side}_opp_goals_avg_{window}"] = rowwise_nanmean(opp_goals.iloc[:, idx])
        out[f"{side}_goal_diff_avg_{window}"] = rowwise_nanmean(goal_diff.iloc[:, idx])
        out[f"{side}_rating_avg_{window}"] = rowwise_nanmean(ratings.iloc[:, idx])
        out[f"{side}_opp_rating_avg_{window}"] = rowwise_nanmean(opp_ratings.iloc[:, idx])
        out[f"{side}_rating_diff_avg_{window}"] = rowwise_nanmean(rating_diff.iloc[:, idx])
        out[f"{side}_played_home_rate_{window}"] = rowwise_nanmean(is_play_home.iloc[:, idx])
        out[f"{side}_cup_match_rate_{window}"] = rowwise_nanmean(is_cup_hist.iloc[:, idx])
        same_league = league_hist.iloc[:, idx].eq(current_league, axis=0).where(league_hist.iloc[:, idx].notna())
        out[f"{side}_same_league_rate_{window}"] = same_league.mean(axis=1, skipna=True).astype("float32")

    out[f"{side}_goal_diff_sum_10"] = rowwise_nansum(goal_diff)
    out[f"{side}_goals_std_10"] = goals.std(axis=1, skipna=True).astype("float32")
    out[f"{side}_opp_goals_std_10"] = opp_goals.std(axis=1, skipna=True).astype("float32")
    out[f"{side}_rating_diff_std_10"] = rating_diff.std(axis=1, skipna=True).astype("float32")
    out[f"{side}_rating_diff_min_10"] = rating_diff.min(axis=1, skipna=True).astype("float32")
    out[f"{side}_rating_diff_max_10"] = rating_diff.max(axis=1, skipna=True).astype("float32")

    out[f"{side}_points_trend_3_vs_10"] = out[f"{side}_points_avg_3"] - out[f"{side}_points_avg_10"]
    out[f"{side}_goals_trend_3_vs_10"] = out[f"{side}_goals_avg_3"] - out[f"{side}_goals_avg_10"]
    out[f"{side}_defense_trend_3_vs_10"] = out[f"{side}_opp_goals_avg_3"] - out[f"{side}_opp_goals_avg_10"]
    out[f"{side}_rating_trend_3_vs_10"] = out[f"{side}_rating_avg_3"] - out[f"{side}_rating_avg_10"]

    match_date_cols = window_cols(side, "match_date", 10)
    rest_days = pd.DataFrame(index=df.index)
    future_flags = []
    for idx, col in enumerate(match_date_cols, start=1):
        history_date = safe_to_datetime(df[col])
        days_since = (current_date - history_date).dt.days.astype("float32")
        future_flag = days_since < 0
        future_flags.append(future_flag)
        days_since = days_since.mask(future_flag)
        rest_days[f"days_{idx}"] = days_since
        out[f"{side}_days_since_last_match_{idx}"] = days_since
    out[f"{side}_has_future_history_flag"] = np.column_stack(future_flags).any(axis=1).astype("float32")
    out[f"{side}_avg_rest_days_3"] = rowwise_nanmean(rest_days.iloc[:, :3])
    out[f"{side}_avg_rest_days_5"] = rowwise_nanmean(rest_days.iloc[:, :5])
    out[f"{side}_avg_rest_days_10"] = rowwise_nanmean(rest_days.iloc[:, :10])
    out[f"{side}_min_rest_days_10"] = rest_days.min(axis=1, skipna=True).astype("float32")
    out[f"{side}_max_rest_days_10"] = rest_days.max(axis=1, skipna=True).astype("float32")
    out[f"{side}_std_rest_days_10"] = rest_days.std(axis=1, skipna=True).astype("float32")

    home_masked_points = points.where(is_play_home == 1.0)
    away_masked_points = points.where(is_play_home == 0.0)
    home_masked_goals = goals.where(is_play_home == 1.0)
    away_masked_goals = goals.where(is_play_home == 0.0)
    out[f"{side}_points_when_play_home_avg_10"] = rowwise_nanmean(home_masked_points)
    out[f"{side}_points_when_play_away_avg_10"] = rowwise_nanmean(away_masked_points)
    out[f"{side}_goals_when_play_home_avg_10"] = rowwise_nanmean(home_masked_goals)
    out[f"{side}_goals_when_play_away_avg_10"] = rowwise_nanmean(away_masked_goals)

    same_coach = coach_hist.eq(current_coach, axis=0).where(coach_hist.notna())
    out[f"{side}_same_coach_rate_10"] = same_coach.mean(axis=1, skipna=True).astype("float32")
    out[f"{side}_coach_change_flag"] = (out[f"{side}_same_coach_rate_10"] < 1.0).astype("float32")
    out[f"{side}_coach_unique_count_10"] = coach_hist.nunique(axis=1, dropna=True).astype("float32")

    league_change = league_hist.ne(league_hist.shift(axis=1)) & league_hist.notna() & league_hist.shift(axis=1).notna()
    out[f"{side}_league_switch_count_10"] = league_change.sum(axis=1).astype("float32")
    return out


def make_relative_features(features):
    out = pd.DataFrame(index=features.index)
    for base in [
        "points_avg_3", "points_avg_5", "points_avg_10",
        "goals_avg_3", "goals_avg_5", "goals_avg_10",
        "opp_goals_avg_3", "opp_goals_avg_5", "opp_goals_avg_10",
        "goal_diff_avg_3", "goal_diff_avg_5", "goal_diff_avg_10",
        "rating_avg_3", "rating_avg_5", "rating_avg_10",
        "rating_diff_avg_3", "rating_diff_avg_5", "rating_diff_avg_10",
        "avg_rest_days_3", "avg_rest_days_5", "avg_rest_days_10",
        "same_coach_rate_10", "same_league_rate_10",
    ]:
        home_col = f"home_{base}"
        away_col = f"away_{base}"
        if home_col in features.columns and away_col in features.columns:
            out[f"diff_{base}"] = features[home_col] - features[away_col]

    out["home_relevant_venue_points_avg_10"] = features["home_points_when_play_home_avg_10"]
    out["away_relevant_venue_points_avg_10"] = features["away_points_when_play_away_avg_10"]
    out["venue_form_diff"] = out["home_relevant_venue_points_avg_10"] - out["away_relevant_venue_points_avg_10"]
    out["coach_stability_diff"] = features["home_same_coach_rate_10"] - features["away_same_coach_rate_10"]
    out["rest_days_diff_1"] = features["home_days_since_last_match_1"] - features["away_days_since_last_match_1"]
    return out


def build_tabular_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_work = train.copy()
    test_work = test.copy()
    train_work["__is_train"] = 1
    test_work["__is_train"] = 0
    full = pd.concat([train_work, test_work], axis=0, ignore_index=True, sort=False)

    full["match_date_dt"] = safe_to_datetime(full["match_date"])
    full["match_year"] = full["match_date_dt"].dt.year.astype("float32")
    full["match_month"] = full["match_date_dt"].dt.month.astype("float32")
    full["match_day"] = full["match_date_dt"].dt.day.astype("float32")
    full["match_dayofweek"] = full["match_date_dt"].dt.dayofweek.astype("float32")
    full["match_weekofyear"] = full["match_date_dt"].dt.isocalendar().week.astype("float32")
    full["match_is_weekend"] = full["match_dayofweek"].isin([5, 6]).astype("float32")
    full["month_sin"] = np.sin(2 * np.pi * full["match_month"] / 12).astype("float32")
    full["month_cos"] = np.cos(2 * np.pi * full["match_month"] / 12).astype("float32")
    full["dow_sin"] = np.sin(2 * np.pi * full["match_dayofweek"] / 7).astype("float32")
    full["dow_cos"] = np.cos(2 * np.pi * full["match_dayofweek"] / 7).astype("float32")
    full["is_cup_clean"] = safe_bool_to_float(full["is_cup"])
    full["home_coach_missing"] = full["home_team_coach_id"].isna().astype("float32")
    full["away_coach_missing"] = full["away_team_coach_id"].isna().astype("float32")

    history_features = pd.concat(
        [make_team_history_features(full, "home"), make_team_history_features(full, "away")],
        axis=1,
    )
    relative_features = make_relative_features(history_features)
    full = pd.concat([full, history_features, relative_features], axis=1)

    leakage_or_raw_cols = ["id", "target", "score", "match_date", "match_date_dt", "is_cup", "__is_train"]
    raw_team_name_cols = ["home_team_name", "away_team_name"]
    raw_history_date_cols = [
        col
        for col in full.columns
        if col.endswith(tuple(str(i) for i in range(1, 11))) and "history_match_date" in col
    ]
    drop_cols = [col for col in leakage_or_raw_cols + raw_team_name_cols + raw_history_date_cols if col in full.columns]

    feature_full = full.drop(columns=drop_cols)
    feature_full = feature_full.replace([np.inf, -np.inf], np.nan)

    categorical_candidates = [
        "league_id",
        "league_name",
        "home_team_coach_id",
        "away_team_coach_id",
    ]
    categorical_candidates += [
        col for col in feature_full.columns if "history_coach_" in col or "history_league_id_" in col
    ]
    categorical_cols = [col for col in categorical_candidates if col in feature_full.columns]

    for col in feature_full.columns:
        if col in categorical_cols:
            feature_full[col] = feature_full[col].astype("string").fillna("__MISSING__").astype("category")
        elif feature_full[col].dtype == "object":
            converted = pd.to_numeric(feature_full[col], errors="coerce")
            if converted.notna().sum() > 0:
                feature_full[col] = converted.astype("float32")
            else:
                feature_full[col] = feature_full[col].astype("string").fillna("__MISSING__").astype("category")
                categorical_cols.append(col)
        elif str(feature_full[col].dtype) == "boolean":
            feature_full[col] = feature_full[col].astype("float32")

    train_mask = full["__is_train"].eq(1).to_numpy()
    x_train = feature_full.loc[train_mask].reset_index(drop=True)
    x_test = feature_full.loc[~train_mask].reset_index(drop=True)
    x_train, x_test = x_train.align(x_test, join="left", axis=1)
    categorical_cols = [col for col in categorical_cols if col in x_train.columns]
    return x_train, x_test, categorical_cols


def numeric_feature_matrix(x_train: pd.DataFrame) -> pd.DataFrame:
    """Return float matrix for PCA/UMAP (label-encode categoricals)."""
    out = x_train.copy()
    for col in out.columns:
        if str(out[col].dtype) == "category" or out[col].dtype == object:
            out[col] = out[col].astype("string").fillna("__MISSING__").astype("category").cat.codes.astype("float32")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
