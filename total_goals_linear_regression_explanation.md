# Giải thích notebook Total Goals Linear Regression

> Tài liệu đọc kèm `total_goals_linear_regression_solution.ipynb` — dành cho người **mới học machine learning**, biết Python cơ bản.
>
> Mục tiêu: hiểu *tại sao* và *cách* từng bước hoạt động, không cần chạy notebook ngay.

---

## 0. Giới thiệu bài toán

### Mục đích

Notebook này dự đoán **tổng số bàn thắng** (`total_goals = bàn đội nhà + bàn đội khách`) của một trận bóng đá, dựa trên phong độ gần đây của hai đội và thông tin trận (giải đấu, cup hay league, ngày nghỉ, v.v.).

### Khái niệm ML: Regression trên count data

- **Regression** (hồi quy): dự đoán một **số liên tục** — ở đây là tổng bàn (có thể là 0, 1, 2.7, …).
- **Count data** (dữ liệu đếm): biến mục tiêu là số nguyên không âm (0, 1, 2, 3 bàn…).

Ví dụ bóng đá: trận Man City – Arsenal kết thúc 2–1 → `total_goals = 3`. Model sẽ học từ ~110.000 trận lịch sử để đoán tổng bàn của trận mới.

### Tại sao không dùng classification W/D/L?

Bài toán khác trong cùng project dự đoán **kết quả** (Thắng / Hòa / Thua) — đó là **classification** (phân loại). Ở đây ta muốn biết **có bao nhiêu bàn**, không chỉ ai thắng. Hai bài toán bổ sung cho nhau: biết tổng bàn giúp đánh giá trận “nhiều bàn” hay “ít bàn”.

### Output cuối cùng

| File | Nội dung |
|------|----------|
| `output/metrics.json` | Số liệu đánh giá model (MAE, RMSE, R²) |
| `output/preds_test.csv` | Dự đoán `total_goals` cho từng trận trong `test.csv` |

---

## 1. Setup & imports

### Mục đích

Chuẩn bị thư viện và hằng số cấu hình dùng xuyên suốt notebook.

### Khái niệm ML

| Thư viện | Vai trò |
|----------|---------|
| **numpy** | Tính toán số học trên mảng (vector, ma trận) |
| **pandas** | Đọc CSV, xử lý bảng dữ liệu |
| **scikit-learn** | Các thuật toán ML có sẵn (ở đây: `PoissonRegressor`, `StandardScaler`) |
| **matplotlib** | Vẽ biểu đồ EDA |

### Code làm gì

```python
DATA_DIR = Path("dataset")   # Thư mục chứa train.csv, test.csv
OUT_DIR = Path("output")     # Thư mục ghi kết quả
VALID_RATIO = 0.2            # 20% dữ liệu cuối dùng để kiểm tra model
```

- `DATA_DIR` / `OUT_DIR`: đường dẫn tương đối từ root repo.
- `VALID_RATIO = 0.2`: khi đánh giá model, **20% trận mới nhất** (theo ngày) được giữ làm tập validation — xem mục 5.

**Lưu ý:** Cell 0.1/0.2 cài `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `jupyter` nếu máy chưa có. Chỉ cần chạy một lần.

---

## 2. Load data

### Mục đích

Đọc dữ liệu Kaggle, ghép feature với điểm số thật, tạo biến mục tiêu `total_goals`.

### Khái niệm ML: Target (biến mục tiêu)

**Target** là giá trị model cần học để dự đoán. Ở đây: `total_goals`.

### Code làm gì

1. Đọc `dataset/train.csv` — mỗi dòng là một trận, kèm lịch sử 10 trận gần nhất của đội nhà/khách.
2. Đọc `dataset/train_target_and_scores.csv` — cột `score` dạng `"2-1"`.
3. Hàm `parse_total_goals` dùng regex `^\d+-\d+$` để tách bàn nhà + bàn khách.
4. **Merge** hai bảng theo `id` — chỉ giữ trận có score hợp lệ.
5. Đọc `dataset/test.csv` — không có target, dùng để nộp dự đoán.

### Kết quả thực tế (từ notebook)

- ~110.938 trận train có nhãn
- ~72.711 trận test
- Trung bình `total_goals` ≈ **2.76**, độ lệch chuẩn ≈ **1.80**
- Dữ liệu từ 2019-12 đến 2021-05

### Sai lầm thường gặp

- Parse score sai format → nhiều `NaN` → mất dữ liệu. Notebook loại bỏ các dòng không parse được.
- Dùng thông tin từ tương lai (ví dụ score của trận chưa diễn ra) — ở bước load, score chỉ có trên train đã kết thúc.

---

## 3. Feature engineering

### Mục đích

Biến dữ liệu thô thành **18 đặc trưng số** (features) mà model có thể học.

### Khái niệm ML: Feature (đặc trưng)

**Feature** là thông tin đầu vào giúp model dự đoán target. Ví dụ: “đội nhà trung bình ghi 1.8 bàn/trận trong 10 trận gần đây” là một feature.

### 18 features (nhóm chính)

| Nhóm | Ví dụ feature | Ý nghĩa bóng đá |
|------|---------------|-----------------|
| **Side stats** (12) | `home_avg_goals_for`, `away_days_since_last` | Phong độ 10 trận gần nhất mỗi đội: bàn ghi, bàn thủng lưới, hiệu số, tỷ lệ sân nhà, cup, ngày nghỉ |
| **Tổng hợp** (2) | `sum_avg_goals_for` | Cộng thống kê hai đội — trận “hai hàng công mạnh” thường nhiều bàn hơn |
| **League** (1) | `league_goal_rate` | Trung bình tổng bàn theo giải — Premier League và giải hạng thấp có “nhịp bàn” khác nhau |
| **Flags** (3) | `is_cup`, `home_missing_rest_days` | Trận cup, thiếu dữ liệu ngày nghỉ |

**Cố ý không dùng:** `win_rate`, `draw_rate`, `points_per_game` — liên quan kết quả thắng/hòa/thua, không trực tiếp mô tả số bàn.

### Data leakage — rò rỉ dữ liệu

**Leakage** xảy ra khi thông tin từ tương lai hoặc từ tập test “lọt” vào lúc train, khiến metric đánh giá **ảo** (quá đẹp).

Notebook tránh leakage bằng:

1. **`league_goal_encoding`**: tính trung bình `total_goals` theo `league_id` **chỉ trên train fold** (không dùng valid/test khi tính map).
2. **`rest_days_impute_values`**: median ngày nghỉ impute **chỉ từ train fold**.
3. League lạ (chưa thấy khi train) → dùng **global mean** làm fallback.

```python
# Ý tưởng: chỉ lấy các dòng train_idx khi tính league map
league_map, global_mean = league_goal_encoding(df, y_all, row_idx=train_idx)
```

### Sai lầm thường gặp

- Tính mean-encoding trên **toàn bộ** train + valid → valid “nhìn thấy” thống kê tương lai → MAE giảm giả.
- Shuffle random thay vì split theo thời gian → model học pattern quá khứ nhưng đánh giá trên quá khứ “giả lập tương lai” sai cách (xem mục 5).

---

## 4. EDA (Exploratory Data Analysis)

### Mục đích

Nhìn nhanh phân phối target trước khi train — hiểu dữ liệu tránh chọn model/metric mù quáng.

### Khái niệm ML: EDA

**EDA** = khám phá dữ liệu bằng thống kê mô tả và biểu đồ, chưa train model.

### Code làm gì

Vẽ **histogram** (biểu đồ tần suất) của `total_goals`:

- Đỉnh quanh **2–3 bàn** — đa số trận không quá cao.
- Đuôi phải dài — ít trận có 7–8+ bàn (trận “bàn thắng đập đổ”).

### Tại sao quan trọng?

- Xác nhận target là count không âm → hợp lý dùng Poisson (mục 5).
- Biết phân phối lệch → metric như MAE dễ diễn giải hơn R² thuần túy.
- Phát hiện lỗi dữ liệu (ví dụ nhiều giá trị âm bất thường).

---

## 5. Train & validate

### Mục đích

Huấn luyện model, so sánh với baseline đơn giản, đo chất lượng trên tập validation **theo thời gian**.

### Khái niệm ML: Time-based validation

Dữ liệu bóng đá có **thứ tự thời gian**. Cách đúng:

1. Sắp `match_date` tăng dần.
2. **80% trận cũ** = train, **20% trận mới** = valid.

Giống thực tế: dùng quá khứ để dự đoán tương lai gần — không shuffle random.

### Baseline vs PoissonRegressor

| | Baseline (mean) | PoissonRegressor |
|---|-----------------|------------------|
| **Ý tưởng** | Mọi trận đều dự đoán = trung bình tổng bàn train (~2.80) | Học trọng số từ 18 features |
| **MAE (valid)** | ~1.41 | ~**1.36** |
| **RMSE (valid)** | ~1.76 | ~**1.70** |
| **R² (valid)** | — | ~**0.05** |

**Baseline** là “sàn” tối thiểu: model phức tạp phải **tốt hơn** baseline mới đáng dùng. Ở đây Poisson thắng nhẹ nhưng rõ ràng.

### PoissonRegressor là gì?

- Hồi quy **Poisson** — phù hợp khi target là **số đếm** (bàn thắng).
- Dự đoán luôn **≥ 0** (khác linear regression thường có thể ra số âm).
- Pipeline: `StandardScaler` (chuẩn hóa feature) → `PoissonRegressor(max_iter=2000)`.

Ví dụ intuition: nếu cả hai đội đều `avg_goals_for` cao và `league_goal_rate` cao, model đẩy dự đoán lên gần 3–4 bàn; trận phòng thủ chặt → gần 2 bàn.

### Giải thích metric cho người mới

| Metric | Công thức ý tưởng | Đọc thế nào (ví dụ MAE 1.36) |
|--------|-------------------|-------------------------------|
| **MAE** (Mean Absolute Error) | Trung bình \|dự đoán − thật\| | Sai trung bình **~1.36 bàn**/trận |
| **RMSE** (Root Mean Squared Error) | Căn bậc hai của trung bình bình phương sai số | Phạt nặng sai số lớn; thường ≥ MAE |
| **R²** (hệ số xác định) | Model giải thích được bao nhiêu % biến thiên target | ~0.05 = giải thích ít — bóng đá vốn khó dự đoán |

**Clip predictions:** sau predict, giá trị bị cắt trong `[0, p99(total_goals_train)]` (p99 ≈ 8) — tránh dự đoán 15 bàn cho trận hiếm.

### Sai lầm thường gặp

- `train_test_split(..., shuffle=True)` trên dữ liệu thời gian → đánh giá lạc quan sai.
- Dùng `LinearRegression` cho count → dự đoán âm, không hợp lý.
- Chỉ nhìn R² cao mà bỏ qua baseline — có thể model không học được gì hữu ích.

---

## 6. Full refit & predict test

### Mục đích

Sau khi đã chọn Poisson và kiểm tra trên valid, **train lại trên toàn bộ** ~110.938 trận có nhãn để dự đoán `test.csv`.

### Khái niệm ML: Refit

**Refit** = huấn luyện lại model trên nhiều dữ liệu hơn trước khi deploy/nộp bài. Validation chỉ để **chọn và đánh giá** — không bỏ phí 20% train khi predict test.

### Code làm gì

1. Tính lại `league_map` và `rest_days` trên **full train** (không còn chia valid).
2. `build_features` cho full train và test.
3. Fit `PoissonRegressor` pipeline trên toàn bộ `X_full`, `y_full`.
4. Predict `test_df` → `clip` → ghi `output/preds_test.csv`:

```text
id,total_goals_pred
17761448,2.85
...
```

### Liên hệ output

- Mỗi dòng test có `id` và `total_goals_pred` (float ≥ 0).
- Số dòng = số dòng `test.csv` (~72.711).

---

## 7. Metrics & outputs

### Mục đích

Lưu lại toàn bộ số liệu đánh giá và metadata vào `output/metrics.json` để tái lập và báo cáo.

### Schema chính (đọc file thực tế)

```json
{
  "n_train": 88751,
  "n_valid": 22187,
  "n_full_train": 110938,
  "n_features": 18,
  "poisson_mae": 1.362,
  "poisson_rmse": 1.700,
  "poisson_r2": 0.050,
  "baseline_mae": 1.406,
  "baseline_rmse": 1.755,
  "baseline_mean_total_goals": 2.80
}
```

### Diễn giải số liệu

- **Poisson MAE 1.36**: trên 20% trận mới nhất, dự đoán lệch trung bình ~1.4 bàn — với bóng đá, đây là mức hợp lý cho baseline đơn giản.
- **Cải thiện so baseline**: MAE giảm ~0.04, RMSE giảm ~0.05 — nhỏ nhưng nhất quán, chứng tỏ features có tín hiệu.
- **R² ≈ 0.05**: phần lớn biến thiên tổng bàn do yếu tố ngẫu nhiên (phạt đền, thẻ đỏ,…) mà 18 feature không nắm hết.

File `notes` trong JSON ghi lại các quyết định thiết kế (Poisson, clip, time split, leakage).

---

## 8. Tóm tắt & học thêm

### Pipeline end-to-end

```text
CSV → parse total_goals → 18 features (tránh leakage)
     → EDA histogram
     → time split 80/20 → baseline vs Poisson → MAE/RMSE/R²
     → refit full train → preds_test.csv + metrics.json
```

### Bài học chính cho người mới ML

1. **Chọn đúng loại bài toán** — regression count ≠ classification W/D/L.
2. **Feature engineering** thường quan trọng hơn đổi thuật toán “hào nhoáng”.
3. **Validation theo thời gian** với dữ liệu chuỗi thời gian (sports, finance, logs).
4. **Luôn có baseline** — nếu model phức tạp không thắt baseline, cần xem lại.
5. **Tránh leakage** — metric đẹp nhưng deploy thất bại thường do leakage.

### Gợi ý đọc thêm

- [Poisson regression (Wikipedia)](https://en.wikipedia.org/wiki/Poisson_regression) — tại sao dùng cho count data.
- scikit-learn: [`PoissonRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PoissonRegressor.html), [`Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html).
- Time-based split / leakage: tìm “temporal validation” hoặc “data leakage in machine learning”.
- Plan kỹ thuật chi tiết hơn: `total_goals_linear_regression_plan.md` trong cùng repo.

---

*Tài liệu này mirror 9 section (0–8) của notebook. Chạy **Run All** trên `total_goals_linear_regression_solution.ipynb` để tái tạo `output/`.*
