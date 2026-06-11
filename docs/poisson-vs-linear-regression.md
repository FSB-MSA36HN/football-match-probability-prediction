# PoissonRegressor vs Linear Regression

**Tóm tắt:** Tổng số bàn là **dữ liệu đếm** (0, 1, 2, …). Hồi quy tuyến tính thường (OLS) có thể dự đoán số âm; `PoissonRegressor` luôn cho kết quả ≥ 0 và dùng loss phù hợp dữ liệu đếm. Đây là lý do pipeline chọn Poisson.

> Đọc metric đánh giá: [total-goals-metrics.md](./total-goals-metrics.md)

---

## 1. Bài toán là gì?

Dự đoán **tổng số bàn thắng** mỗi trận:

```text
total_goals = home_goals + away_goals
```

Parse từ cột `score` (vd. `2-1` → `total_goals = 3`). Đây là **count data** — chỉ số nguyên không âm.

- Khoảng **110.000 trận** có nhãn
- Features: thống kê 10 trận gần nhất mỗi đội + thông tin giải
- Validation: **chia theo thời gian** — 80% trận sớm train, 20% trận muộn valid (theo `match_date`), tránh “nhìn trước tương lai”

---

## 2. Linear Regression (OLS) — cách hoạt động

**OLS** (Ordinary Least Squares) = hồi quy tuyến tính cổ điển trong `sklearn.linear_model.LinearRegression`.

Giả định chính:

- Target như số liên tục, gần phân phối chuẩn (hình chuông)
- Dự đoán = tổ hợp tuyến tính của features: `ŷ = w·x + b`
- Loss = tổng bình phương sai số
- Output có thể là **bất kỳ số thực nào**, kể cả âm

Với total goals, OLS **có thể dự đoán -0.3 bàn** — vô nghĩa. Có thể `clip` sau predict (`max(0, ŷ)`), nhưng đó là **vá lỗi hậu kỳ**, không phải thiết kế cho dữ liệu đếm.

```python
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ols = make_pipeline(StandardScaler(), LinearRegression())
ols.fit(X_train, y_train)
pred = ols.predict(X_valid)  # có thể chứa giá trị âm
```

---

## 3. PoissonRegressor — cách hoạt động

`PoissonRegressor` mô hình hóa target theo **phân phối Poisson** — phân phối chuẩn cho “đếm sự kiện hiếm” (ở đây: tổng bàn trong 90 phút).

Điểm khác biệt chính:

- Target: số đếm, không âm
- Dự đoán luôn ≥ 0 nhờ **log-link**: model tính trên log-scale rồi lấy `exp()` → kết quả không âm
- Loss: **Poisson deviance** (tương đương tối đa hóa likelihood Poisson)
- **Heteroscedasticity** (phương sai thay đổi theo mean): trận nhiều bàn thường biến động hơn — Poisson xử lý tự nhiên

```python
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

poisson = make_pipeline(
    StandardScaler(),
    PoissonRegressor(max_iter=2000),
)
poisson.fit(X_train, y_train)
pred = poisson.predict(X_valid)  # luôn ≥ 0
```

`StandardScaler` scale **features** (18 biến), không scale target. Giúp model hội tụ ổn định hơn.

---

## 4. Tại sao chọn Poisson, không dùng OLS?

### 4.1 Dữ liệu đếm, không phải số liên tục

`total_goals` là số nguyên 0, 1, 2, … — không giống chiều cao hay nhiệt độ. Phân phối thực tế lệch phải, hay gặp 2–3 bàn.

### 4.2 Không cần vá số âm

| Vấn đề OLS | Poisson xử lý |
|------------|---------------|
| Có thể predict âm | Log-link → output luôn ≥ 0 |
| Phải clip thủ công | Không cần clip vì lý do âm |

Sau predict vẫn **clip trần** ở percentile 99 train (~**8.0 bàn**) để tránh trận blowout hiếm kéo prediction quá cao. Đây là xử lý outlier, khác với vá predict âm của OLS.

### 4.3 Loss phù hợp bản chất dữ liệu

OLS phạt sai số bình phương đối xứng: sai 5 khi thực tế 2 = sai 2 khi thực tế 5. Với dữ liệu đếm, sai lệch ở vùng mean cao có ý nghĩa thống kê khác — Poisson deviance phản ánh đúng hơn.

### 4.4 Kết quả thực nghiệm

Trên valid set (~**22.187** trận):

| Metric | Baseline (mean) | PoissonRegressor |
|--------|-----------------|------------------|
| MAE | 1.406 | **1.362** |
| RMSE | 1.755 | **1.700** |
| R² | — | 0.050 |

Poisson beat baseline ~3% MAE. R² thấp phản ánh bóng đá nhiều nhiễu — nhưng chọn Poisson vẫn đúng về **mặt mô hình hóa**, không chỉ vì số liệu.

---

## 5. Pipeline (tóm tắt)

### Features (18 biến)

- Thống kê 10 trận gần nhất mỗi đội: avg goals for/against, goal diff, tỷ lệ sân nhà, tỷ lệ cúp, số ngày nghỉ
- Aggregate: `sum_avg_goals_for`, `sum_avg_goals_against`
- `league_goal_rate`: mean-encoding theo giải (chỉ tính trên train để tránh leakage)
- Loại bỏ win_rate/draw_rate/points_per_game — không liên quan trực tiếp số bàn

### Tránh leakage

- Chia theo `match_date`, không shuffle ngẫu nhiên
- `league_goal_rate` và impute `rest_days` (median ~7 ngày) chỉ fit trên train fold
- Sau validation, model **refit toàn bộ labeled train** rồi predict test

### Model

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

## 6. Khi nào vẫn dùng Linear Regression?

OLS hợp lý khi:

- Target **liên tục** và gần phân phối chuẩn (giá nhà, nhiệt độ)
- Sai số âm/dương đều có ý nghĩa
- Cần đọc hệ số trực tiếp trên scale gốc (Poisson đọc trên log-scale)

Với **total goals**, các điều kiện trên không thỏa → **PoissonRegressor là lựa chọn mặc định**.

---

## 7. Tóm tắt nhanh

```text
total_goals ∈ {0, 1, 2, ...}  → dữ liệu đếm
Linear Regression             → có thể âm, giả định phân phối chuẩn
PoissonRegressor + log-link   → luôn ≥ 0, loss cho count data
StandardScaler (features)       → hội tụ ổn định
Clip trần p99 (~8.0 bàn)      → xử lý outlier, không phải vá âm
Kết quả valid                 → MAE 1.362, RMSE 1.700, R² 0.050
```

**Nguồn số liệu:** `output/metrics.json`

**Tài liệu liên quan:**

- [total-goals-metrics.md](./total-goals-metrics.md) — cách đọc MAE/RMSE/R²
- [README.md](./README.md) — mục lục

---

## 8. Tham khảo

- scikit-learn: [PoissonRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PoissonRegressor.html)
