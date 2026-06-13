# Running Time Benchmark (§6.6)

| Task | Model | Samples | Features | Wall-clock (s) | Big-O estimate |
|------|-------|---------|----------|----------------|----------------|
| main_poisson | PoissonRegressor + StandardScaler | 110,938 | 18 | 0.188 | O(n * p * i) — i = IRLS iterations (~10–50 for Poisson GLM) |
| bonus_lightgbm | LightGBM multiclass (1/5 StratifiedKFold, early stopping) | 88,750 | 369 | 85.448 | O(n * trees * depth * log(leaves)) per fold |
| bonus_catboost | CatBoost MultiClass (1/5 StratifiedKFold, early stopping) | 88,750 | 369 | 1378.165 | O(n * trees * depth * cat_splits) per fold |

Notes:
- Poisson: full labeled main-task train set.
- LightGBM/CatBoost: single StratifiedKFold train fold; multiply ~×5 for full OOF.