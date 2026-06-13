# Phase 2 Report Content (THA-604)

**Purpose:** Copy-ready English sections for insertion into `submission/Machine Learning Final Report Football Match Prediction.docx` (Phase 3 — [THA-605](/THA/issues/THA-605)).

**Data sources:** `output/final_report/eda_stats.json`, `output/metrics.json`, `output/final_report/running_time_benchmark.json`, figures in `output/final_report/`.

**Figure mapping for docx:**

| Figure file | Suggested caption |
|-------------|-------------------|
| `eda_total_goals_histogram.png` | Figure X — Distribution of total goals (main task train set) |
| `eda_hda_distribution.png` | Figure X — Match outcome distribution (Home / Draw / Away) |
| `eda_missing_rates.png` | Figure X — Missing-data rates for key columns |
| `eda_matches_by_year.png` | Figure X — Labeled matches by calendar year |
| `pca_main_task_2d.png` | Figure X — PCA 2D projection of 18 main-task features |
| `umap_bonus_task_2d.png` | Figure X — UMAP 2D projection of bonus W/D/L features |

---

## 3.2.1. Data Pre-processing

Before feature engineering, raw CSV rows pass through a fixed cleaning pipeline shared by both the main regression task and the bonus classification task.

### Score parsing and target construction (main task)

The regression target `total_goals` is derived from the `score` column in `train_target_and_scores.csv`. Only strings matching the pattern `^\s*(\d+)\s*-\s*(\d+)\s*$` (e.g., `2-1`, ` 3 - 0 `) are accepted. The parser sums home and away goals; rows with invalid or unparseable scores are dropped after an inner join on `id`. This yields **110,938** labeled main-task rows (see `output/metrics.json`: `n_full_train = 110,938`).

### Date and boolean normalization

- **Dates:** `match_date` and historical `*_team_history_match_date_*` columns are converted with `pd.to_datetime(..., errors="coerce")`. Invalid dates become `NaT` and propagate to derived features (e.g., rest days) rather than crashing the pipeline.
- **Booleans:** Logical fields such as `is_cup` and `is_play_home` are coerced to numeric `{0, 1}` via safe parsing of `True`/`False`, `1`/`0`, and missing values.

### Missing-value handling

| Column / feature | Missing rate (main train) | Treatment |
|------------------|---------------------------|-----------|
| `home_team_history_match_date_1` | 1.04% | Drives `home_missing_rest_days = 1`; rest days imputed separately |
| `away_team_history_match_date_1` | 1.11% | Drives `away_missing_rest_days = 1`; rest days imputed separately |
| `home_team_history_goal_1` | 1.04% | Excluded from rolling means via `skipna=True` in `_safe_mean` |
| `away_team_history_goal_1` | 1.11% | Same as above |
| `league_id` | 0.00% | Used directly; unseen leagues at inference fall back to global mean |
| `home_team_coach_id` | 19.58% | Bonus task: `home_coach_missing` flag; CatBoost treats ID as categorical |
| `away_team_coach_id` | 19.66% | Bonus task: `away_coach_missing` flag |

**Rest days imputation (main task):** When the most recent historical match date is missing, `days_since_last` is filled with the **median rest days computed on the training fold only** (time-based split). On the full labeled set this median is **6.93 days (home)** and **6.94 days (away)**; if no valid values exist, the fallback is 7 days. Binary flags `home_missing_rest_days` and `away_missing_rest_days` tell the model that imputation occurred.

**Post-feature NaN/Inf cleanup:** After building the 18 numeric features, any remaining `NaN` or `±Inf` is replaced with `0.0` so `PoissonRegressor` receives a finite matrix.

### Leakage control

- `league_goal_rate` uses **mean-encoding of total goals per `league_id` computed only on the training fold** during validation; the same rule applies to rest-day medians.
- The bonus task **drops `score` and `target` from feature columns** so the realized match result cannot leak into predictors.

### Prediction post-processing (main task)

Poisson predictions are clipped to **[0, p99(total_goals on train)]**. With the current split, the upper bound is **8.0** goals (`output/metrics.json`: `pred_clip_upper_p99_train = 8.0`). This caps rare blowout outliers without forcing negative predictions (Poisson already enforces non-negativity in expectation).

### Probability post-processing (bonus task)

Raw multiclass probabilities undergo: (1) `NaN → uniform 1/3`, (2) clip to `[ε, 1−ε]` with `ε = 10⁻¹⁵` to avoid `log(0)` in Log-Loss, (3) row-wise normalization so `p_home + p_draw + p_away = 1`.

---

## 3.3. Statistical Data Analysis

We analyze the **main-task labeled set** (110,938 matches, Dec 2019 – May 2021) and the **raw W/D/L train distribution** used by the bonus task on the same underlying rows.

### Dataset overview

| Statistic | Value |
|-----------|-------|
| Labeled main-task rows | 110,938 |
| Raw CSV columns | 190 |
| Date range | 2019-12-01 to 2021-05-01 |
| Train / validation (time split, 80/20) | 88,751 / 22,187 |

Matches are concentrated in **2020** (71,588 rows, 64.5%) because COVID-related calendar compression increased fixture density in available leagues.

### Target distribution — total goals

| Statistic | Value |
|-----------|-------|
| Mean | 2.76 |
| Std. dev. | 1.80 |
| Median | 3.0 |
| Mode | 2 |
| Min / Max | 0 / 18 |
| Skewness | 0.80 (right-skewed) |

The histogram (Figure — `eda_total_goals_histogram.png`) shows a unimodal, right-skewed count distribution: most matches finish with 2–3 total goals, while high-scoring outliers (8+ goals) are rare. The sample mean (2.76) is slightly below the global train mean used in the baseline (2.80 on the 80% time slice), consistent with moderate temporal non-stationarity.

### Class balance — Home / Draw / Away

| Outcome | Count | Share |
|---------|------:|------:|
| Home win | 48,113 | 43.4% |
| Draw | 27,651 | 24.9% |
| Away win | 35,174 | 31.7% |

Home advantage is visible in the label distribution (Figure — `eda_hda_distribution.png`). The draw class is the minority (~25%), which foreshadows weak draw recall in the bonus classifier despite good Log-Loss.

### Missing-data profile

Historical slot `_1` (most recent match) is missing for ~1% of home/away rows; coach IDs are missing for ~20% (Figure — `eda_missing_rates.png`). Missingness is handled explicitly via flags and imputation rather than listwise deletion, preserving sample size.

### Top leagues by match count

Premier League (5,565), Club Friendlies (3,724), and Primera División (2,369) dominate the labeled set. Mean-encoding by `league_id` therefore captures large-sample league scoring rates while smaller leagues shrink toward the global mean.

---

## 3.4. Dimensionality Reduction Visualization

Rubric requires at least one linear projection (PCA/SVD) and one nonlinear embedding (t-SNE or UMAP). We apply **PCA on the 18 main-task features** and **UMAP on a stratified sample of bonus-task features**.

### PCA — main task (18 features)

We standardize the 18 Poisson-regression features and project onto the first two principal components (15,000-row random sample, `random_state = 42`).

| Component | Explained variance |
|-----------|-------------------|
| PC1 | 17.96% |
| PC2 | 16.33% |
| **PC1 + PC2** | **34.30%** |

The 2D scatter (Figure — `pca_main_task_2d.png`) is colored by realized `total_goals`. PC1 and PC2 jointly explain only ~34% of variance — expected for noisy football count data — yet a mild gradient appears: higher total goals tend toward one tail of PC1. No sharp clusters emerge, supporting the low R² (~0.05) observed in Section 6.2: linear structure in 18 hand-crafted features explains only a small fraction of goal-count variance.

### UMAP — bonus task (369 engineered features)

On an 8,000-row stratified sample of the bonus feature matrix (369 numeric/categorical-derived columns), we fit UMAP with `n_neighbors = 30`, `min_dist = 0.1`, `random_state = 42` after standardization.

The embedding (Figure — `umap_bonus_task_2d.png`) separates **home** and **away** wins more visibly than **draw**, consistent with class-imbalance effects. Draw points intermingle with home/away regions, matching the ~5.7% draw recall reported in Section 6.4. UMAP is used for **exploratory visualization only**; no fold information enters the embedding fit beyond the fixed sample.

---

## 6.1.1. Hyperparameter Selection Rationale

### Main task — Poisson regression

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `StandardScaler` | default | Poisson GLM is fit on scaled features so regularization-free IRLS converges reliably across features with different scales (goals vs. rates vs. days). |
| `PoissonRegressor(max_iter=2000)` | sklearn defaults otherwise | Count-data likelihood; no manual `alpha` tuning — a single strong baseline with interpretable coefficients. `max_iter=2000` prevents rare non-convergence on 110k rows. |
| Validation split | `VALID_RATIO = 0.2`, time-ordered | Simulates forecasting future matches; hyperparameters are **not** grid-searched to avoid overfitting the temporal holdout. |
| Prediction clip | `[0, p99(train)]` | Regularizes extreme Poisson expectations on rare high-scoring matches. |

**Design choice:** The main task prioritizes **correct problem framing** (Poisson GLM for non-negative counts) and **leakage-safe validation** over exhaustive tuning. MAE improvement over the mean baseline (~0.05) is modest but stable.

### Bonus task — LightGBM, CatBoost, ensemble

Both GBDT models share a **slow learning rate + many trees + early stopping** pattern suited to 110k-row tabular data with heterogeneous categorical IDs.

| Parameter | LightGBM | CatBoost | Rationale |
|-----------|----------|----------|-----------|
| Learning rate | 0.03 | 0.03 | Small steps reduce overfitting on noisy football outcomes; paired with up to 5,000 trees. |
| Tree budget | `n_estimators=5000` | `iterations=5000` | Upper cap; **early stopping (200 rounds)** selects effective tree count on each fold. |
| Capacity | `num_leaves=63`, `max_depth=-1` | `depth=6` | LightGBM leaf-wise growth captures interactions; CatBoost symmetric depth-6 trees handle categoricals natively. |
| Regularization | `reg_alpha=0.1`, `reg_lambda=1.0`, `min_child_samples=50`, subsample 0.85 | `l2_leaf_reg=5` | Limits memorization of sparse historical patterns. |
| Early stopping | 200 rounds, `multi_logloss` | 200 rounds, `MultiClass` | Directly aligns stopping with the submission metric (Log-Loss). |
| Ensemble α | tuned on OOF | tuned on OOF | `P = α·P_LGBM + (1−α)·P_CatBoost`; α search minimizes OOF Log-Loss, combining complementary errors (LightGBM 1.023, CatBoost 1.005 → ensemble 1.005). |

**Design choice:** Rather than manual grid search, **early stopping on stratified fold validation** acts as adaptive hyperparameter selection for tree count. Categorical-heavy features (coach, league IDs) motivate CatBoost alongside LightGBM speed.

---

## 6.6. Computational Complexity and Running Time

Wall-clock times were measured on a single local CPU run (`scripts/final_report_phase1_artifacts.py`). Absolute seconds vary by hardware; relative scale and Big-O class remain informative.

| Task | Model | Samples | Features | Wall-clock (s) | Full pipeline estimate | Complexity class |
|------|-------|--------:|---------:|---------------:|------------------------|------------------|
| Main | PoissonRegressor + StandardScaler | 110,938 | 18 | **0.19** | same (one full fit) | O(n · p · i), i = IRLS iterations |
| Bonus | LightGBM multiclass (1/5 fold) | 88,750 | 369 | **85.4** | ~427 s (×5 OOF) | O(n · trees · depth · log leaves) per fold |
| Bonus | CatBoost MultiClass (1/5 fold) | 88,750 | 369 | **1,378.2** | ~6,891 s (×5 OOF) | O(n · trees · depth · cat splits) per fold |

**Interpretation:**

- The main Poisson pipeline trains in **sub-second** time — suitable for rapid iteration on feature design.
- LightGBM completes one fold in **~1.4 minutes** (~7 minutes estimated for full 5-fold OOF).
- CatBoost is **~16× slower per fold** on this dataset (3,477 trees vs. 45 for LightGBM after early stopping), trading compute for lower Log-Loss.
- Feature engineering for both tasks is **O(n · w)** with fixed history window w = 10 matches per team, dominated at scale by GBDT fitting rather than pandas transforms.

Poisson regression is the clear choice when latency matters; the bonus ensemble targets accuracy on probability outputs where Log-Loss gains justify minutes of training.

---

## 10. Bibliography

1. Cameron, A. C., & Trivedi, P. K. (2013). *Regression Analysis of Count Data* (2nd ed.). Cambridge University Press. — Theoretical foundation for Poisson regression on non-negative count targets such as total goals.

2. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*. — Leaf-wise GBDT used for the bonus multiclass probability task.

3. Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased Boosting with Categorical Features. *NeurIPS*. — Native categorical handling for coach/league ID features.

4. McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. *arXiv:1802.03426*. — Nonlinear embedding in Section 3.4.

5. Kaggle. (n.d.). *Soccer Match Prediction Dataset* — Competition data source for train/test CSVs used in this project.

---

## Metric cross-check (acceptance)

Values below match `output/metrics.json` within ±0.01:

| Metric | Report text | `metrics.json` |
|--------|-------------|----------------|
| Poisson MAE | 1.36 | 1.3620 |
| Baseline MAE | 1.41 | 1.4062 |
| Poisson R² | 0.05 | 0.0496 |
| n_train / n_valid | 88,751 / 22,187 | ✓ |
| n_features | 18 | ✓ |
| Clip upper | 8.0 | 8.0 |

Bonus Log-Loss (OOF): LightGBM **1.023**, CatBoost **1.005**, Ensemble **1.005** — from `probability_time_series_plan.md` / notebook evaluation, unchanged in this phase.
