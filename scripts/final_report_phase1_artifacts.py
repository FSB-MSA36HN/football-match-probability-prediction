#!/usr/bin/env python3
"""
Phase 1 artifacts for ML Final Report (THA-603, THA-609).

Generates EDA statistics, PCA/UMAP figures, running-time benchmarks,
pipeline diagram, feature importance, baseline comparison, and error analysis
for ContentCreator to embed in the docx report.

Run from repo root:
    python scripts/final_report_phase1_artifacts.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from total_goals_linear_regression_solution import (  # noqa: E402
    VALID_RATIO,
    build_features,
    clip_predictions,
    league_goal_encoding,
    load_data,
    rest_days_impute_values,
    time_split_by_match_date,
)
from wdl_feature_engineering import build_tabular_features, numeric_feature_matrix  # noqa: E402

DATA_DIR = ROOT / "dataset"
OUT_DIR = ROOT / "output" / "final_report"
METRICS_PATH = ROOT / "output" / "metrics.json"
LGB_IMPORTANCE_PATH = DATA_DIR / "feature_importance_lgb.csv"
RANDOM_STATE = 42
UMAP_SAMPLE_SIZE = 8000
BENCHMARK_LGB_FOLDS = 1
METRIC_TOLERANCE = 0.01
TOP_N_FEATURES = 10


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_eda_stats(df: pd.DataFrame, y_all: pd.Series, raw_train: pd.DataFrame) -> dict:
    """EDA statistics for §3.3 (English labels for report)."""
    dt = pd.to_datetime(df["match_date"], errors="coerce")
    skew = float(scipy_stats.skew(y_all, nan_policy="omit"))

    key_cols = [
        "home_team_history_match_date_1",
        "away_team_history_match_date_1",
        "home_team_history_goal_1",
        "away_team_history_goal_1",
        "league_id",
        "home_team_coach_id",
        "away_team_coach_id",
    ]
    missing_rates = {
        col: round(float(df[col].isna().mean()), 4) for col in key_cols if col in df.columns
    }

    hda = raw_train["target"].value_counts(normalize=True).to_dict() if "target" in raw_train.columns else {}
    hda_counts = raw_train["target"].value_counts().to_dict() if "target" in raw_train.columns else {}

    matches_by_year = dt.dt.year.value_counts().sort_index().astype(int).to_dict()
    matches_by_league = (
        df.groupby("league_name", observed=True).size().sort_values(ascending=False).head(15).astype(int).to_dict()
        if "league_name" in df.columns
        else {}
    )

    return {
        "dataset": {
            "n_labeled_main_task": int(len(df)),
            "n_raw_train_rows": int(len(raw_train)),
            "n_columns_raw_train": int(raw_train.shape[1]),
            "date_min": str(dt.min().date()) if dt.notna().any() else None,
            "date_max": str(dt.max().date()) if dt.notna().any() else None,
        },
        "total_goals": {
            "mean": round(float(y_all.mean()), 4),
            "std": round(float(y_all.std()), 4),
            "skewness": round(skew, 4),
            "min": int(y_all.min()),
            "max": int(y_all.max()),
            "median": round(float(y_all.median()), 4),
            "mode": int(y_all.mode().iloc[0]),
        },
        "hda_class_distribution": {
            "proportions": {k: round(float(v), 4) for k, v in hda.items()},
            "counts": {k: int(v) for k, v in hda_counts.items()},
        },
        "missing_rates_key_columns": missing_rates,
        "matches_by_year": {str(k): int(v) for k, v in matches_by_year.items()},
        "top_leagues_by_match_count": matches_by_league,
    }


def export_eda_figures(df: pd.DataFrame, y_all: pd.Series, raw_train: pd.DataFrame, stats: dict) -> None:
    # total_goals histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(y_all, bins=range(0, 12), edgecolor="black", alpha=0.75, color="#4C72B0")
    mean_val = stats["total_goals"]["mean"]
    ax.axvline(mean_val, color="#C44E52", linestyle="--", linewidth=1.5, label=f"Mean = {mean_val:.2f}")
    ax.set_title("Distribution of total_goals (main task train set)")
    ax.set_xlabel("Total goals per match")
    ax.set_ylabel("Number of matches")
    ax.legend()
    _save_fig(fig, OUT_DIR / "eda_total_goals_histogram.png")

    # H/D/A bar chart
    if stats["hda_class_distribution"]["counts"]:
        labels = list(stats["hda_class_distribution"]["counts"].keys())
        counts = [stats["hda_class_distribution"]["counts"][k] for k in labels]
        props = [stats["hda_class_distribution"]["proportions"].get(k, 0) for k in labels]
        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(labels, counts, color=["#2ECC71", "#F39C12", "#3498DB"], edgecolor="black")
        ax.set_title("Match outcome distribution (home / draw / away)")
        ax.set_ylabel("Number of matches")
        for bar, prop in zip(bars, props):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{prop:.1%}",
                ha="center",
                va="bottom",
                fontsize=10,
            )
        _save_fig(fig, OUT_DIR / "eda_hda_distribution.png")

    # Missing rates
    if stats["missing_rates_key_columns"]:
        fig, ax = plt.subplots(figsize=(10, 5))
        items = list(stats["missing_rates_key_columns"].items())
        names = [k.replace("_team_history_", "\n") for k, _ in items]
        vals = [v * 100 for _, v in items]
        ax.barh(names, vals, color="#95A5A6", edgecolor="black")
        ax.set_xlabel("Missing rate (%)")
        ax.set_title("Missing data rate for key columns")
        ax.invert_yaxis()
        _save_fig(fig, OUT_DIR / "eda_missing_rates.png")

    # Matches by year
    if stats["matches_by_year"]:
        years = sorted(int(y) for y in stats["matches_by_year"])
        counts = [stats["matches_by_year"][str(y)] for y in years]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(years, counts, color="#8E44AD", edgecolor="black")
        ax.set_title("Number of labeled matches by year")
        ax.set_xlabel("Year")
        ax.set_ylabel("Match count")
        _save_fig(fig, OUT_DIR / "eda_matches_by_year.png")


def export_pca_figure(df: pd.DataFrame, y_all: pd.Series) -> dict:
    rest_fill = rest_days_impute_values(df)
    league_map, global_mean = league_goal_encoding(df, y_all)
    x_all = build_features(df, rest_days_fill=rest_fill, league_map=league_map, global_mean=global_mean)

    sample_idx = np.random.default_rng(RANDOM_STATE).choice(len(x_all), size=min(15000, len(x_all)), replace=False)
    x_sample = x_all.iloc[sample_idx]
    y_sample = y_all.iloc[sample_idx]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_sample)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(x_scaled)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=y_sample, cmap="viridis", alpha=0.35, s=8, edgecolors="none")
    ax.set_title("PCA 2D — 18 main-task features (colored by total_goals)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("total_goals")
    _save_fig(fig, OUT_DIR / "pca_main_task_2d.png")

    return {
        "n_features": int(x_all.shape[1]),
        "n_samples_plotted": int(len(sample_idx)),
        "explained_variance_ratio_pc1": round(float(pca.explained_variance_ratio_[0]), 4),
        "explained_variance_ratio_pc2": round(float(pca.explained_variance_ratio_[1]), 4),
        "explained_variance_ratio_total_2d": round(float(pca.explained_variance_ratio_.sum()), 4),
        "feature_names": list(x_all.columns),
    }


def export_umap_figure(raw_train: pd.DataFrame) -> dict:
    try:
        import umap
    except ImportError as exc:
        raise SystemExit("umap-learn is required: pip install umap-learn") from exc

    test_stub = raw_train.head(1).drop(columns=["target"], errors="ignore")
    x_train, _, _ = build_tabular_features(raw_train, test_stub)
    x_numeric = numeric_feature_matrix(x_train)
    y_labels = raw_train["target"].map({"home": 0, "draw": 1, "away": 2})

    rng = np.random.default_rng(RANDOM_STATE)
    n = min(UMAP_SAMPLE_SIZE, len(x_numeric))
    idx = rng.choice(len(x_numeric), size=n, replace=False)
    x_sub = x_numeric.iloc[idx]
    y_sub = y_labels.iloc[idx]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_sub)

    reducer = umap.UMAP(n_components=2, random_state=RANDOM_STATE, n_neighbors=30, min_dist=0.1)
    coords = reducer.fit_transform(x_scaled)

    color_map = {0: "#2ECC71", 1: "#F39C12", 2: "#3498DB"}
    label_map = {0: "home", 1: "draw", 2: "away"}
    fig, ax = plt.subplots(figsize=(8, 6))
    for cls in (0, 1, 2):
        mask = y_sub == cls
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=color_map[cls],
            label=label_map[cls],
            alpha=0.4,
            s=10,
            edgecolors="none",
        )
    ax.set_title(f"UMAP 2D — bonus W/D/L features (n={n:,} sample)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(markerscale=2)
    _save_fig(fig, OUT_DIR / "umap_bonus_task_2d.png")

    return {
        "n_features_engineered": int(x_numeric.shape[1]),
        "n_samples_plotted": int(n),
        "umap_params": {"n_neighbors": 30, "min_dist": 0.1, "random_state": RANDOM_STATE},
    }


def benchmark_running_times(df: pd.DataFrame, y_all: pd.Series, raw_train: pd.DataFrame) -> dict:
    results: dict = {"hardware_note": "Single run wall-clock on local machine; times vary by CPU.", "tasks": {}}

    # --- Main task: Poisson ---
    rest_fill = rest_days_impute_values(df)
    league_map, global_mean = league_goal_encoding(df, y_all)
    x_all = build_features(df, rest_days_fill=rest_fill, league_map=league_map, global_mean=global_mean)
    n, p = x_all.shape

    t0 = time.perf_counter()
    model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    model.fit(x_all, y_all)
    poisson_sec = time.perf_counter() - t0

    results["tasks"]["main_poisson"] = {
        "model": "PoissonRegressor + StandardScaler",
        "n_samples": int(n),
        "n_features": int(p),
        "wall_clock_seconds": round(poisson_sec, 3),
        "big_o_estimate": "O(n * p * i) — i = IRLS iterations (~10–50 for Poisson GLM)",
    }

    # --- Bonus: LightGBM (1 fold) ---
    try:
        import lightgbm as lgb
        from lightgbm import LGBMClassifier
    except ImportError:
        results["tasks"]["bonus_lightgbm"] = {"error": "lightgbm not installed"}
    else:
        test_stub = raw_train.head(1).drop(columns=["target"], errors="ignore")
        x_train, _, cat_cols = build_tabular_features(raw_train, test_stub)
        y = raw_train["target"].map({"home": 0, "draw": 1, "away": 2}).astype("int64")
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        tr_idx, va_idx = next(folds.split(x_train, y))

        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": 0.03,
            "num_leaves": 63,
            "n_estimators": 5000,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbosity": -1,
        }
        t0 = time.perf_counter()
        lgb_model = LGBMClassifier(**params)
        lgb_model.fit(
            x_train.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=[(x_train.iloc[va_idx], y.iloc[va_idx])],
            eval_metric="multi_logloss",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        lgb_sec = time.perf_counter() - t0
        results["tasks"]["bonus_lightgbm"] = {
            "model": "LightGBM multiclass (1/5 StratifiedKFold, early stopping)",
            "n_samples_train_fold": int(len(tr_idx)),
            "n_features": int(x_train.shape[1]),
            "n_trees_fitted": int(lgb_model.best_iteration_ or lgb_model.n_estimators),
            "wall_clock_seconds": round(lgb_sec, 3),
            "full_5fold_estimate_seconds": round(lgb_sec * 5, 1),
            "big_o_estimate": "O(n * trees * depth * log(leaves)) per fold",
        }

    # --- Bonus: CatBoost (1 fold) ---
    try:
        from catboost import CatBoostClassifier
    except ImportError:
        results["tasks"]["bonus_catboost"] = {"error": "catboost not installed"}
    else:
        test_stub = raw_train.head(1).drop(columns=["target"], errors="ignore")
        x_train, _, cat_cols = build_tabular_features(raw_train, test_stub)
        y = raw_train["target"].map({"home": 0, "draw": 1, "away": 2}).astype("int64")
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        tr_idx, va_idx = next(folds.split(x_train, y))

        cat_frame = x_train.copy()
        for col in cat_cols:
            cat_frame[col] = cat_frame[col].astype("string").fillna("__MISSING__")

        t0 = time.perf_counter()
        cb_model = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=5000,
            learning_rate=0.03,
            depth=6,
            random_seed=RANDOM_STATE,
            verbose=False,
            early_stopping_rounds=200,
            cat_features=cat_cols,
        )
        cb_model.fit(cat_frame.iloc[tr_idx], y.iloc[tr_idx], eval_set=(cat_frame.iloc[va_idx], y.iloc[va_idx]))
        cb_sec = time.perf_counter() - t0
        results["tasks"]["bonus_catboost"] = {
            "model": "CatBoost MultiClass (1/5 StratifiedKFold, early stopping)",
            "n_samples_train_fold": int(len(tr_idx)),
            "n_features": int(x_train.shape[1]),
            "n_trees_fitted": int(cb_model.tree_count_),
            "wall_clock_seconds": round(cb_sec, 3),
            "full_5fold_estimate_seconds": round(cb_sec * 5, 1),
            "big_o_estimate": "O(n * trees * depth * cat_splits) per fold",
        }

    return results


def write_benchmark_markdown(benchmark: dict, path: Path) -> None:
    lines = [
        "# Running Time Benchmark (§6.6)",
        "",
        "| Task | Model | Samples | Features | Wall-clock (s) | Big-O estimate |",
        "|------|-------|---------|----------|----------------|----------------|",
    ]
    for key, row in benchmark["tasks"].items():
        if "error" in row:
            lines.append(f"| {key} | — | — | — | — | {row['error']} |")
            continue
        samples = row.get("n_samples") or row.get("n_samples_train_fold", "—")
        lines.append(
            f"| {key} | {row['model']} | {samples:,} | {row['n_features']} | "
            f"{row['wall_clock_seconds']} | {row['big_o_estimate']} |"
        )
    lines.append("")
    lines.append("Notes:")
    lines.append("- Poisson: full labeled main-task train set.")
    lines.append("- LightGBM/CatBoost: single StratifiedKFold train fold; multiply ~×5 for full OOF.")
    path.write_text("\n".join(lines), encoding="utf-8")


def _rmse(y_true, y_pred) -> float:
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def _prepare_time_split_features(
    df: pd.DataFrame, y_all: pd.Series, valid_ratio: float = VALID_RATIO
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, np.ndarray, np.ndarray, float]:
    train_idx, valid_idx = time_split_by_match_date(df, valid_ratio=valid_ratio)
    rest_fill = rest_days_impute_values(df, train_idx)
    league_map, global_mean = league_goal_encoding(df, y_all, train_idx)
    x_all = build_features(
        df,
        rest_days_fill=rest_fill,
        league_map=league_map,
        global_mean=global_mean,
    )
    x_train, y_train = x_all.iloc[train_idx], y_all.iloc[train_idx]
    x_valid, y_valid = x_all.iloc[valid_idx], y_all.iloc[valid_idx]
    pred_upper = float(np.quantile(y_train.to_numpy(), 0.99))
    return x_all, x_train, y_train, x_valid, y_valid, train_idx, valid_idx, pred_upper


def export_ml_pipeline_diagram() -> None:
    """Publication-style ML pipeline diagram for §3.2."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")

    boxes = [
        (0.2, 1.6, 1.8, 1.2, "Raw CSV\n(train/test)", "#E8F4FD"),
        (2.4, 1.6, 1.8, 1.2, "Parse score\n→ total_goals", "#D5E8D4"),
        (4.6, 1.6, 2.0, 1.2, "Feature eng.\n(18 numeric)", "#FFF2CC"),
        (7.0, 1.6, 1.8, 1.2, "Time split\n(80/20)", "#F8CECC"),
        (9.2, 1.6, 2.2, 1.2, "PoissonRegressor\n+ StandardScaler", "#E1D5E7"),
    ]
    for x, y, w, h, label, color in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#333333", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9, fontweight="bold")

    arrow_y = 2.2
    for x_start, x_end in [(2.0, 2.4), (4.2, 4.6), (6.6, 7.0), (8.8, 9.2)]:
        ax.annotate(
            "",
            xy=(x_end, arrow_y),
            xytext=(x_start, arrow_y),
            arrowprops=dict(arrowstyle="->", color="#333333", lw=1.5),
        )

    ax.text(
        5.5,
        0.5,
        "Main task: predict total_goals | Bonus: W/D/L (LightGBM/CatBoost) | No test-label leakage",
        ha="center",
        va="center",
        fontsize=9,
        style="italic",
        color="#555555",
    )
    ax.set_title("ML Pipeline — Football Match Total Goals Prediction", fontsize=12, fontweight="bold", pad=12)
    _save_fig(fig, OUT_DIR / "ml_pipeline_diagram.png")


def export_poisson_feature_importance(df: pd.DataFrame, y_all: pd.Series) -> dict:
    """Top-10 standardized Poisson coefficients (fit on full labeled train)."""
    rest_fill = rest_days_impute_values(df)
    league_map, global_mean = league_goal_encoding(df, y_all)
    x_all = build_features(
        df,
        rest_days_fill=rest_fill,
        league_map=league_map,
        global_mean=global_mean,
    )
    model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    model.fit(x_all, y_all)
    coefs = model.named_steps["poissonregressor"].coef_
    feature_names = list(x_all.columns)
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefs.astype(float),
            "abs_coefficient": np.abs(coefs).astype(float),
        }
    ).sort_values("abs_coefficient", ascending=False)
    top = importance.head(TOP_N_FEATURES).copy()
    top["rank"] = range(1, len(top) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#2ECC71" if c >= 0 else "#E74C3C" for c in top["coefficient"]]
    ax.barh(top["feature"][::-1], top["coefficient"][::-1], color=colors[::-1], edgecolor="black")
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_title("Top-10 Poisson feature coefficients (standardized, full train)")
    ax.set_xlabel("Coefficient (positive → more goals)")
    _save_fig(fig, OUT_DIR / "poisson_feature_importance.png")

    payload = {
        "model": "PoissonRegressor + StandardScaler",
        "fit_scope": "full_labeled_train",
        "n_features": int(x_all.shape[1]),
        "n_samples": int(len(x_all)),
        "top_n": TOP_N_FEATURES,
        "features": top[["rank", "feature", "coefficient", "abs_coefficient"]].to_dict(orient="records"),
    }
    (OUT_DIR / "poisson_feature_importance.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def export_lgb_feature_importance() -> dict:
    """Top-10 LightGBM feature importance from precomputed CSV."""
    if not LGB_IMPORTANCE_PATH.exists():
        raise FileNotFoundError(f"Missing {LGB_IMPORTANCE_PATH}")

    importance = pd.read_csv(LGB_IMPORTANCE_PATH)
    top = importance.sort_values("importance", ascending=False).head(TOP_N_FEATURES).copy()
    top["rank"] = range(1, len(top) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top["feature"][::-1], top["importance"][::-1], color="#3498DB", edgecolor="black")
    ax.set_title("Top-10 LightGBM feature importance (bonus W/D/L task)")
    ax.set_xlabel("Mean gain importance (5-fold CV)")
    _save_fig(fig, OUT_DIR / "lgb_feature_importance.png")

    payload = {
        "source": str(LGB_IMPORTANCE_PATH.relative_to(ROOT)),
        "top_n": TOP_N_FEATURES,
        "features": top[["rank", "feature", "importance"]].to_dict(orient="records"),
    }
    (OUT_DIR / "lgb_feature_importance.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def export_baseline_comparison(df: pd.DataFrame, y_all: pd.Series) -> dict:
    """Mean, LinearRegression, Poisson on time-based validation split only."""
    _, x_train, y_train, x_valid, y_valid, train_idx, valid_idx, pred_upper = _prepare_time_split_features(df, y_all)
    baseline_mean = float(y_train.mean())
    baseline_pred = np.full(len(y_valid), baseline_mean, dtype="float32")

    ols_model = make_pipeline(StandardScaler(), LinearRegression())
    ols_model.fit(x_train, y_train)
    ols_pred = clip_predictions(ols_model.predict(x_valid), pred_upper)

    poisson_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    poisson_model.fit(x_train, y_train)
    poisson_pred = clip_predictions(poisson_model.predict(x_valid), pred_upper)

    def _metrics(y_true, y_pred) -> dict:
        return {
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 6),
            "rmse": round(_rmse(y_true, y_pred), 6),
            "r2": round(float(r2_score(y_true, y_pred)), 6),
        }

    payload = {
        "issue": "THA-609",
        "split": "time_based_validation",
        "valid_ratio": VALID_RATIO,
        "n_train": int(len(x_train)),
        "n_valid": int(len(x_valid)),
        "n_features": int(x_train.shape[1]),
        "pred_clip_upper_p99_train": pred_upper,
        "models": {
            "mean_baseline": {
                "description": "Predict train mean total_goals for every valid match",
                "baseline_mean_total_goals": round(baseline_mean, 6),
                **_metrics(y_valid, baseline_pred),
            },
            "linear_regression": {
                "description": "OLS + StandardScaler; predictions clipped to [0, p99(train)]",
                **_metrics(y_valid, ols_pred),
            },
            "poisson": {
                "description": "PoissonRegressor + StandardScaler; predictions clipped to [0, p99(train)]",
                **_metrics(y_valid, poisson_pred),
            },
        },
    }
    (OUT_DIR / "baseline_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def export_error_analysis(df: pd.DataFrame, y_all: pd.Series) -> dict:
    """Residual analysis on validation set + top-20 worst MAE matches."""
    _, x_train, y_train, x_valid, y_valid, train_idx, valid_idx, pred_upper = _prepare_time_split_features(df, y_all)
    poisson_model = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=2000))
    poisson_model.fit(x_train, y_train)
    pred_valid = clip_predictions(poisson_model.predict(x_valid), pred_upper)
    residuals = y_valid.to_numpy() - pred_valid
    abs_errors = np.abs(residuals)

    # Residual scatter: predicted vs actual
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(pred_valid, y_valid, alpha=0.15, s=8, c="#4C72B0", edgecolors="none")
    lim_max = max(float(y_valid.max()), float(pred_valid.max())) + 0.5
    ax.plot([0, lim_max], [0, lim_max], "--", color="#C44E52", linewidth=1.5, label="Perfect prediction")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_title("Predicted vs actual total_goals (validation set)")
    ax.set_xlabel("Predicted total_goals")
    ax.set_ylabel("Actual total_goals")
    ax.legend()
    _save_fig(fig, OUT_DIR / "error_analysis_pred_vs_actual.png")

    # Residual histogram
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=40, color="#95A5A6", edgecolor="black", alpha=0.85)
    ax.axvline(0, color="#C44E52", linestyle="--", linewidth=1.5)
    ax.set_title("Residual distribution (actual − predicted, validation set)")
    ax.set_xlabel("Residual (goals)")
    ax.set_ylabel("Number of matches")
    _save_fig(fig, OUT_DIR / "error_analysis_residual_histogram.png")

    # Worst cases with metadata
    scores = pd.read_csv(DATA_DIR / "train_target_and_scores.csv", low_memory=False)[["id", "score"]]
    valid_df = df.iloc[valid_idx].copy()
    valid_df = valid_df.merge(scores, on="id", how="left")
    valid_df["actual_total_goals"] = y_valid.to_numpy()
    valid_df["predicted_total_goals"] = pred_valid
    valid_df["residual"] = residuals
    valid_df["abs_error"] = abs_errors
    worst = valid_df.nlargest(20, "abs_error")
    worst_out = worst[
        [
            "id",
            "match_date",
            "home_team_name",
            "away_team_name",
            "league_name",
            "is_cup",
            "score",
            "actual_total_goals",
            "predicted_total_goals",
            "residual",
            "abs_error",
        ]
    ].copy()
    worst_out.to_csv(OUT_DIR / "worst_cases.csv", index=False)

    cup_mae = float(valid_df.loc[valid_df["is_cup"].astype(bool), "abs_error"].mean())
    league_mae = float(valid_df.loc[~valid_df["is_cup"].astype(bool), "abs_error"].mean())

    payload = {
        "validation_n": int(len(valid_df)),
        "residual_summary": {
            "mean": round(float(residuals.mean()), 4),
            "std": round(float(residuals.std()), 4),
            "median_abs_error": round(float(np.median(abs_errors)), 4),
            "p90_abs_error": round(float(np.quantile(abs_errors, 0.9)), 4),
            "p99_abs_error": round(float(np.quantile(abs_errors, 0.99)), 4),
        },
        "cup_vs_league_mae": {
            "cup_matches": int(valid_df["is_cup"].astype(bool).sum()),
            "league_matches": int((~valid_df["is_cup"].astype(bool)).sum()),
            "cup_mae": round(cup_mae, 4) if not np.isnan(cup_mae) else None,
            "league_mae": round(league_mae, 4),
        },
        "figures": ["error_analysis_pred_vs_actual.png", "error_analysis_residual_histogram.png"],
        "worst_cases_csv": "worst_cases.csv",
        "worst_cases_top_n": 20,
    }
    (OUT_DIR / "error_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def verify_metrics_against_reference(baseline: dict) -> list[str]:
    """Cross-check Poisson valid metrics vs output/metrics.json (±0.01)."""
    errors: list[str] = []
    if not METRICS_PATH.exists():
        errors.append(f"Missing reference metrics: {METRICS_PATH}")
        return errors

    ref = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    poisson = baseline["models"]["poisson"]
    checks = [
        ("poisson_mae", poisson["mae"], ref.get("poisson_mae")),
        ("poisson_rmse", poisson["rmse"], ref.get("poisson_rmse")),
        ("poisson_r2", poisson["r2"], ref.get("poisson_r2")),
        ("baseline_mae", baseline["models"]["mean_baseline"]["mae"], ref.get("baseline_mae")),
        ("baseline_rmse", baseline["models"]["mean_baseline"]["rmse"], ref.get("baseline_rmse")),
    ]
    for name, got, expected in checks:
        if expected is None:
            errors.append(f"Reference metrics missing key: {name}")
            continue
        if abs(got - float(expected)) > METRIC_TOLERANCE:
            errors.append(f"{name}: got {got}, expected {expected} (tol ±{METRIC_TOLERANCE})")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate final report Phase 1 artifacts")
    parser.add_argument(
        "--skip-running-time-benchmark",
        action="store_true",
        help="Skip LightGBM/CatBoost wall-clock benchmark (slow; reuse existing JSON if present)",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating final report Phase 1 artifacts →", OUT_DIR)

    raw_train = pd.read_csv(DATA_DIR / "train.csv", low_memory=False)
    df, y_all, _ = load_data()

    stats = compute_eda_stats(df, y_all, raw_train)
    export_eda_figures(df, y_all, raw_train, stats)
    pca_meta = export_pca_figure(df, y_all)
    umap_meta = export_umap_figure(raw_train)

    print("Generating THA-609 v2 artifacts...")
    export_ml_pipeline_diagram()
    poisson_fi = export_poisson_feature_importance(df, y_all)
    lgb_fi = export_lgb_feature_importance()
    baseline = export_baseline_comparison(df, y_all)
    error_meta = export_error_analysis(df, y_all)

    metric_errors = verify_metrics_against_reference(baseline)
    if metric_errors:
        for err in metric_errors:
            print(f"METRIC CHECK FAIL: {err}", file=sys.stderr)
        return 1
    print("OK metric cross-check vs output/metrics.json (±0.01)")

    if args.skip_running_time_benchmark and (OUT_DIR / "running_time_benchmark.json").exists():
        benchmark = json.loads((OUT_DIR / "running_time_benchmark.json").read_text(encoding="utf-8"))
        print("SKIP running-time benchmark (reusing existing running_time_benchmark.json)")
    else:
        benchmark = benchmark_running_times(df, y_all, raw_train)

    artifact = {
        "issue": "THA-609",
        "eda": stats,
        "pca": pca_meta,
        "umap": umap_meta,
        "running_time_benchmark": benchmark,
        "poisson_feature_importance": poisson_fi,
        "lgb_feature_importance": lgb_fi,
        "baseline_comparison": baseline,
        "error_analysis": error_meta,
        "figures": [
            "eda_total_goals_histogram.png",
            "eda_hda_distribution.png",
            "eda_missing_rates.png",
            "eda_matches_by_year.png",
            "pca_main_task_2d.png",
            "umap_bonus_task_2d.png",
            "ml_pipeline_diagram.png",
            "poisson_feature_importance.png",
            "lgb_feature_importance.png",
            "error_analysis_pred_vs_actual.png",
            "error_analysis_residual_histogram.png",
        ],
        "data_files": [
            "poisson_feature_importance.json",
            "lgb_feature_importance.json",
            "baseline_comparison.json",
            "error_analysis.json",
            "worst_cases.csv",
        ],
    }

    stats_path = OUT_DIR / "eda_stats.json"
    stats_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    benchmark_path = OUT_DIR / "running_time_benchmark.json"
    benchmark_path.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8")
    write_benchmark_markdown(benchmark, OUT_DIR / "running_time_benchmark.md")

    required = artifact["figures"] + artifact["data_files"]
    for name in required:
        p = OUT_DIR / name
        if not p.exists() or (p.suffix in {".png", ".csv"} and p.stat().st_size < 100):
            print(f"ERROR: missing or invalid artifact: {p}", file=sys.stderr)
            return 1
        print(f"OK {p.name} ({p.stat().st_size:,} bytes)")

    print(f"OK {stats_path}")
    print(f"OK {benchmark_path}")
    print("Poisson valid MAE:", baseline["models"]["poisson"]["mae"])
    print("LinearRegression valid MAE:", baseline["models"]["linear_regression"]["mae"])
    print("Mean baseline valid MAE:", baseline["models"]["mean_baseline"]["mae"])
    print("Poisson fit (benchmark):", benchmark["tasks"]["main_poisson"]["wall_clock_seconds"], "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
