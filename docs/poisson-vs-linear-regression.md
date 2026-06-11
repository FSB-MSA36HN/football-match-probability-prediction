# PoissonRegressor vs Linear Regression — Dự đoán tổng số bàn thắng

Tài liệu giải thích lựa chọn mô hình trong pipeline **Total Goals** của dự án Football Match Probability Prediction.

---

## 1. Bài toán là gì?

Chúng ta dự đoán **tổng số bàn thắng** mỗi trận:

```text
total_goals = home_goals + away_goals
```

Target được parse từ cột `score` (định dạng `H-A`, ví dụ `2-1` → `total_goals = 3`). Đây là **count data** (biến đếm): chỉ nhận các giá trị nguyên không âm `0, 1, 2, 3, ...`.

Pipeline hiện tại nằm trong:

- [`total_goals_linear_regression_plan.md`](../total_goals_linear_regression_plan.md) — dataset contract, feature engineering, validation
- [`total_goals_linear_regression_solution.ipynb`](../total_goals_linear_regression_solution.ipynb) — notebook chạy end-to-end
- [`output/metrics.json`](../output/metrics.json) — kết quả đánh giá trên valid set

---

## 2. Linear Regression (OLS) hoạt động thế nào?

**Ordinary Least Squares (OLS)** — `sklearn.linear_model.LinearRegression` — giả định:

| Khía cạnh | Linear Regression |
|-----------|-------------------|
| **Phân phối target** | Liên tục, gần chuẩn (Gaussian) |
| **Hàm dự đoán** | \(\hat{y} = \mathbf{w}^\top \mathbf{x} + b\) |
| **Loss** | Tổng bình phương sai số: \(\sum (y_i - \hat{y}_i)^2\) |
| **Miền output** | Toàn bộ số thực \((-\infty, +\infty)\) |
| **Ý nghĩa residual** | Sai số có thể dương/âm, phân phối đối xứng quanh 0 |

Với bài toán total goals, OLS **có thể dự đoán giá trị âm** (ví dụ `-0.3` bàn) hoặc số thập phân không tương ứng trực tiếp với một lần ghi bàn. Ta có thể `clip` sau predict (`max(0, ŷ)`), nhưng đó là **vá lỗi hậu kỳ**, không phải mô hình được thiết kế cho count data.

```python
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ols = make_pipeline(StandardScaler(), LinearRegression())
ols.fit(X_train, y_train)  # y_train = total_goals (0, 1, 2, ...)
pred = ols.predict(X_valid)
# pred có thể chứa giá trị âm — không hợp lý về mặt ngữ nghĩa
```

---

## 3. PoissonRegressor hoạt động thế nào?

`sklearn.linear_model.PoissonRegressor` mô hình hóa target theo **phân phối Poisson** — phân phối chuẩn cho số sự kiện hiếm xảy ra trong một khoảng (ở đây: tổng bàn trong 90 phút).

| Khía cạnh | PoissonRegressor |
|-----------|------------------|
| **Phân phối target** | Poisson — count, không âm |
| **Link function** | **Log-link**: \(\log(\mathbb{E}[y \mid \mathbf{x}]) = \mathbf{w}^\top \mathbf{x} + b\) |
| **Dự đoán** | \(\hat{y} = \exp(\mathbf{w}^\top \mathbf{x} + b)\) — **luôn ≥ 0** |
| **Loss** | Deviance âm log-likelihood Poisson (tương đương GLM Poisson) |
| **Heteroscedasticity** | Variance tăng theo mean — phù hợp count (trận nhiều bàn thường biến động hơn) |

```python
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

poisson = make_pipeline(
    StandardScaler(),
    PoissonRegressor(max_iter=2000),
)
poisson.fit(X_train, y_train)
pred = poisson.predict(X_valid)  # luôn không âm nhờ exp()
```

**Lưu ý:** `StandardScaler` scale **feature** (18 biến phong độ, league rate, v.v.), không scale target. Scaling giúp hội tụ ổn định khi fit GLM — pattern giống notebook hiện tại.

---

## 4. Tại sao total goals nên dùng Poisson, không dùng OLS?

### 4.1 Count data, không phải continuous

`total_goals` là **số nguyên đếm**, không phải chiều cao hay nhiệt độ. Phân phối thực tế lệch phải, có mode quanh 2–3 bàn — không Gaussian.

### 4.2 Non-negativity tự nhiên

| Vấn đề với OLS | Cách Poisson xử lý |
|----------------|-------------------|
| Có thể predict âm | Log-link → \(\exp(\cdot)\) → output ≥ 0 |
| Phải clip thủ công | Không cần clip vì lý do âm (vẫn có thể clip upper cho outlier hiếm) |

Trong repo, ta vẫn **clip upper** ở p99 train (~8.0 bàn) để tránh trận blowout hiếm kéo prediction quá cao — xem `pred_clip_upper_p99_train` trong [`output/metrics.json`](../output/metrics.json). Đây là xử lý outlier, khác với việc vá predict âm của OLS.

### 4.3 Loss function phù hợp bản chất dữ liệu

OLS penalize sai số bình phương đối xứng: predict `5` khi thực tế `2` bị phạt như predict `2` khi thực tế `5`. Với count, sai lệch ở vùng mean cao có ý nghĩa thống kê khác — Poisson deviance phản ánh đúng likelihood của count.

### 4.4 Kết quả thực nghiệm trong repo

Trên valid set time-based (20% cuối theo `match_date`), từ [`output/metrics.json`](../output/metrics.json):

| Metric | Baseline (mean) | PoissonRegressor |
|--------|-----------------|------------------|
| MAE | 1.406 | **1.362** |
| RMSE | 1.755 | **1.700** |
| R² | — | 0.050 |

Poisson beat baseline ~3% MAE. R² thấp phản ánh bóng đá nhiều nhiễu (VAR, thẻ đỏ, penalty không có trong feature) — nhưng lựa chọn Poisson vẫn đúng về **mặt mô hình hóa**, không chỉ vì metric.

---

## 5. Pipeline thực tế trong repo

### 5.1 Dataset contract

```text
dataset/train.csv
dataset/train_target_and_scores.csv   # cột score → parse total_goals
dataset/test.csv
```

Chi tiết schema và output: [`total_goals_linear_regression_plan.md` §1](../total_goals_linear_regression_plan.md).

### 5.2 Feature & validation

- **18 features**: phong độ 10 trận (goals for/against, rest days, cup rate, `league_goal_rate`, …)
- **Time-based split**: 80% đầu train / 20% cuối valid — tránh leakage thời gian
- **Leakage prevention**: `league_goal_rate` và impute `rest_days` chỉ tính trên train fold

### 5.3 Model pipeline (snippet từ plan)

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor

model = make_pipeline(
    StandardScaler(),
    PoissonRegressor(max_iter=2000),
)
model.fit(X_train, y_train)
```

Sau validation, model được **refit trên toàn bộ labeled train** rồi predict `test.csv` → ghi [`output/preds_test.csv`](../output/preds_test.csv).

---

## 6. Khi nào vẫn có thể dùng Linear Regression?

OLS vẫn hợp lý khi:

- Target **liên tục** và gần Gaussian (giá nhà, nhiệt độ)
- Sai số âm/dương đều có ý nghĩa
- Cần interpret coefficient trực tiếp trên scale gốc (Poisson coefficient interpret trên log-scale)

Với **total goals**, các điều kiện trên không thỏa → **PoissonRegressor là lựa chọn mặc định đúng**.

---

## 7. Tóm tắt nhanh

```text
total_goals ∈ {0, 1, 2, ...}     → count data
Linear Regression                 → có thể âm, giả định Gaussian
PoissonRegressor + log-link       → luôn ≥ 0, loss/likelihood cho count
StandardScaler (features only)    → ổn định hội tụ GLM
Clip upper p99                    → xử lý outlier hiếm, không phải vá âm
```

**Quyết định kiến trúc:** reversible (có thể thử OLS làm ablation), blast radius nhỏ (chỉ ảnh hưởng module total goals), đã verify bằng metrics trong `output/metrics.json`.

---

## 8. Đọc thêm

- Plan triển khai: [`total_goals_linear_regression_plan.md`](../total_goals_linear_regression_plan.md)
- Notebook: [`total_goals_linear_regression_solution.ipynb`](../total_goals_linear_regression_solution.ipynb)
- Ghi chú trình bày Q&A: [`presentation_plan_total_goals.md` §5](../presentation_plan_total_goals.md)
- scikit-learn: [PoissonRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PoissonRegressor.html)
