# Total Goals Linear Regression — Implementation Plan

> **Mục tiêu:** Dự đoán **tổng số bàn thắng** (`total_goals`) cho từng trận bóng đá từ lịch sử 10 trận gần nhất và metadata trận, sử dụng `PoissonRegressor` phù hợp count data.

---

## 0. Executive Summary

Bài toán là **regression trên count data**: dự đoán tổng bàn (`home_goals + away_goals`) từ dữ liệu lịch sử đa giải (2019–2026).

| Thành phần | Chi tiết |
|------------|----------|
| **Model chính** | `PoissonRegressor` (scikit-learn) — dự đoán luôn ≥ 0, khớp bản chất count |
| **Metric** | MAE, RMSE, R² trên time-based valid set (20% cuối theo `match_date`) |
| **Hiệu năng hiện tại** | MAE ~1.36 (baseline mean ~1.41), RMSE ~1.70, R² ~0.05 |
| **Deliverable** | `total_goals_linear_regression_solution.ipynb` (Run All) + outputs |

Chiến lược: **giữ nguyên logic/model đã chứng minh** — chỉ chuẩn hóa format báo cáo (plan + notebook self-contained).

---

## 1. Dataset Contract

### 1.1 Input Files

Notebook đọc từ thư mục `dataset/`:

```text
dataset/train.csv
dataset/train_target_and_scores.csv
dataset/test.csv
```

### 1.2 Schema

| File | Rows (observed) | Ghi chú |
|------|-----------------|---------|
| `train.csv` | ~110,938 | Features trận + lịch sử 10 trận mỗi đội |
| `train_target_and_scores.csv` | ~110,938 | Cột `id`, `score` (format `H-A`) |
| `test.csv` | ~72,711 | Không có target |

### 1.3 Target Construction

```python
total_goals = home_goals + away_goals  # parse từ score regex ^\d+-\d+$
```

- Chỉ giữ rows có `score` hợp lệ.
- Merge `train.csv` với `train_target_and_scores.csv` theo `id`.

### 1.4 Required Output Files

```text
output/metrics.json
output/preds_test.csv
```

**`preds_test.csv` format:**

```text
id,total_goals_pred
17761448,2.85
...
```

Yêu cầu:
- Row count = số dòng `test.csv`
- Cột `id` (int64), `total_goals_pred` (float, ≥ 0)
- Không chứa NaN hoặc inf

**`metrics.json` schema:** xem §4.3.

---

## 2. Feature Engineering (18 features)

Logic feature engineering đã được port vào notebook (self-contained). Không thêm feature mới trong scope này.

### 2.1 Side Statistics (home/away)

Từ 10 trận lịch sử gần nhất mỗi đội:

| Feature | Mô tả |
|---------|-------|
| `{side}_avg_goals_for` | Trung bình bàn ghi được |
| `{side}_avg_goals_against` | Trung bình bàn thủng lưới |
| `{side}_avg_goal_diff` | `avg_goals_for - avg_goals_against` |
| `{side}_hist_play_home_rate` | Tỷ lệ sân nhà trong lịch sử |
| `{side}_hist_cup_rate` | Tỷ lệ trận cup trong lịch sử |
| `{side}_days_since_last` | Số ngày từ trận gần nhất (impute median nếu thiếu) |

`side` ∈ {`home`, `away`} → 12 features.

### 2.2 Aggregates

| Feature | Mô tả |
|---------|-------|
| `sum_avg_goals_for` | `home_avg_goals_for + away_avg_goals_for` |
| `sum_avg_goals_against` | `home_avg_goals_against + away_avg_goals_against` |

### 2.3 League Encoding

| Feature | Mô tả |
|---------|-------|
| `league_goal_rate` | Mean-encoding `league_id` = trung bình `total_goals` theo giải, **tính trên train fold only** (tránh leakage) |

### 2.4 Flags

| Feature | Mô tả |
|---------|-------|
| `is_cup` | Trận cup hay không |
| `home_missing_rest_days` | Flag thiếu ngày nghỉ home |
| `away_missing_rest_days` | Flag thiếu ngày nghỉ away |

### 2.5 Loại bỏ có chủ đích

Không dùng: `win_rate`, `draw_rate`, `points_per_game`, rating, coach — không liên quan số bàn.

---

## 3. Validation & Training

### 3.1 Time-Based Split

```python
VALID_RATIO = 0.2
# Sort theo match_date, 80% đầu = train, 20% cuối = valid
```

### 3.2 Leakage Prevention

- `rest_days_impute_values`: median tính **chỉ trên train fold**
- `league_goal_encoding`: map tính **chỉ trên train fold**
- Global mean fallback cho league lạ

### 3.3 Model Pipeline

```python
make_pipeline(
    StandardScaler(),
    PoissonRegressor(max_iter=2000)
)
```

### 3.4 Prediction Clipping

```python
clip(pred, lower=0, upper=p99(total_goals_on_train))
```

### 3.5 Baseline

Mean `total_goals` trên train fold — so sánh MAE với Poisson.

### 3.6 Full Refit

Sau validation, refit Poisson trên **toàn bộ labeled train** để predict `test.csv`.

---

## 4. Notebook Structure Required

Mirror `football_match_probability_solution.ipynb`:

| Section | Nội dung |
|---------|----------|
| **Title** | Mô tả bài toán total goals, outputs |
| **0.1 Install macOS/Linux** | numpy, pandas, scikit-learn, matplotlib, jupyter |
| **0.2 Install Windows** | Tương tự |
| **1. Imports & Config** | `DATA_DIR`, `OUT_DIR`, `RANDOM_STATE`, `VALID_RATIO` |
| **2. Load Data** | Merge train + scores, parse `total_goals` |
| **3. Feature Engineering** | Self-contained functions (không import `main.py`) |
| **4. EDA** | Distribution `total_goals`, date range, missing rates |
| **5. Train & Validate** | Baseline vs Poisson, in MAE/RMSE/R² |
| **6. Full Refit & Predict Test** | Refit full train, write `preds_test.csv` |
| **7. Save Metrics** | Write `metrics.json` |
| **8. Summary** | Top metrics, preview preds, output paths |

### 4.1 Config Constants

```python
DATA_DIR = Path("dataset")
OUT_DIR = Path("output")
RANDOM_STATE = 42
VALID_RATIO = 0.2
```

### 4.2 Quality Requirements

- Chạy top-to-bottom không lỗi (Run All)
- Markdown headings rõ ràng (tiếng Việt ưu tiên)
- Self-contained — không `import` từ `main.py`
- Metric numbers tương đương script hiện tại (MAE ~1.36 ±0.02)

### 4.3 metrics.json Schema

```json
{
  "n_train": int,
  "n_valid": int,
  "n_full_train": int,
  "n_features": 18,
  "features": ["is_cup", "..."],
  "model": "poisson",
  "league_encoding": "mean_on_train",
  "pred_clip_upper_p99_train": float,
  "pred_clip_upper_p99_full": float,
  "rest_days_impute_median": {"home": float, "away": float},
  "baseline_mean_total_goals": float,
  "baseline_mae": float,
  "baseline_rmse": float,
  "poisson_mae": float,
  "poisson_rmse": float,
  "poisson_r2": float,
  "notes": ["..."]
}
```

---

## 5. Acceptance Criteria

```
[ ] total_goals_linear_regression_plan.md tồn tại ở root, đủ sections
[ ] total_goals_linear_regression_solution.ipynb tồn tại ở root, Run All pass
[ ] output/metrics.json với poisson_mae ~1.36 (±0.02)
[ ] output/preds_test.csv có cột id, total_goals_pred; row count = test.csv
[ ] Không regression logic so với implementation trước đó
```

---

## 6. Out of Scope

- Cải thiện model (feature mới, hyperparameter tuning)
- Bài W/D/L (`football_match_probability_*`)
- `git push` (board push thủ công)
- Folder `total_goals_linear_regression/` đã xóa; outputs ghi vào `output/` ở root repo
