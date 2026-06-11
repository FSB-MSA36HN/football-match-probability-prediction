# PoissonRegressor vs Linear Regression — Dự đoán tổng số bàn thắng

Tài liệu giải thích lựa chọn mô hình trong pipeline **Total Goals** của dự án Football Match Probability Prediction.

---

## 1. Bài toán là gì?

Chúng ta dự đoán **tổng số bàn thắng** mỗi trận:

```text
total_goals = home_goals + away_goals
```

Target được parse từ cột `score` (định dạng `H-A`, ví dụ `2-1` → `total_goals = 3`). Đây là **count data** (biến đếm): chỉ nhận các giá trị nguyên không âm `0, 1, 2, 3, ...`.

Dữ liệu huấn luyện gồm khoảng **110.000 trận** có nhãn (features trận đấu + thống kê 10 trận gần nhất mỗi đội). Validation dùng **time-based split**: 80% trận sớm hơn làm train, 20% trận muộn hơn (theo `match_date`) làm valid set — tránh leakage thời gian.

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

**Lưu ý:** `StandardScaler` scale **feature** (18 biến phong độ, league rate, v.v.), không scale target. Scaling giúp hội tụ ổn định khi fit GLM.

---

## 4. Tại sao total goals nên dùng Poisson, không dùng OLS?

### 4.1 Count data, không phải continuous

`total_goals` là **số nguyên đếm**, không phải chiều cao hay nhiệt độ. Phân phối thực tế lệch phải, có mode quanh 2–3 bàn — không Gaussian.

### 4.2 Non-negativity tự nhiên

| Vấn đề với OLS | Cách Poisson xử lý |
|----------------|-------------------|
| Có thể predict âm | Log-link → \(\exp(\cdot)\) → output ≥ 0 |
| Phải clip thủ công | Không cần clip vì lý do âm (vẫn có thể clip upper cho outlier hiếm) |

Sau predict, ta vẫn **clip upper** ở percentile 99 của train (~**8.0 bàn**) để tránh trận blowout hiếm kéo prediction quá cao. Đây là xử lý outlier, khác với việc vá predict âm của OLS.

### 4.3 Loss function phù hợp bản chất dữ liệu

OLS penalize sai số bình phương đối xứng: predict `5` khi thực tế `2` bị phạt như predict `2` khi thực tế `5`. Với count, sai lệch ở vùng mean cao có ý nghĩa thống kê khác — Poisson deviance phản ánh đúng likelihood của count.

### 4.4 Kết quả thực nghiệm

Trên valid set time-based (20% cuối theo `match_date`, ~22.000 trận):

| Metric | Baseline (mean) | PoissonRegressor |
|--------|-----------------|------------------|
| MAE | 1.406 | **1.362** |
| RMSE | 1.755 | **1.700** |
| R² | — | 0.050 |

Poisson beat baseline ~3% MAE. R² thấp phản ánh bóng đá nhiều nhiễu (VAR, thẻ đỏ, penalty không có trong feature) — nhưng lựa chọn Poisson vẫn đúng về **mặt mô hình hóa**, không chỉ vì metric.

---

## 5. Thiết kế pipeline (khái niệm)

### 5.1 Feature engineering

Pipeline dùng **18 features** tổng hợp từ phong độ gần đây:

- Thống kê 10 trận gần nhất mỗi đội: avg goals for/against, goal diff, tỷ lệ sân nhà, tỷ lệ cúp, số ngày nghỉ
- Aggregate: `sum_avg_goals_for`, `sum_avg_goals_against`
- `league_goal_rate`: mean-encoding theo giải đấu (chỉ tính trên train fold để tránh leakage)
- Loại bỏ win_rate/draw_rate/points_per_game — không liên quan trực tiếp đến số bàn

### 5.2 Validation & leakage prevention

- **Time-based split** theo `match_date`: không shuffle ngẫu nhiên
- `league_goal_rate` và impute `rest_days` (median ~7 ngày) chỉ fit trên train fold
- Sau validation, model **refit trên toàn bộ labeled train** rồi predict test set

### 5.3 Model pipeline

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
Clip upper p99 (~8.0 bàn)         → xử lý outlier hiếm, không phải vá âm
```

**Quyết định kiến trúc:** reversible (có thể thử OLS làm ablation), blast radius nhỏ (chỉ ảnh hưởng module total goals), đã verify bằng metrics trên valid set (MAE 1.362, RMSE 1.700, R² 0.050).

---

## 8. Tham khảo ngoài

- scikit-learn: [PoissonRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PoissonRegressor.html)
