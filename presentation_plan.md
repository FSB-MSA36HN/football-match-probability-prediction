# Kế hoạch thuyết trình — Dự đoán tổng số bàn thắng (Total Goals)

## Slide deck (12 slide)

### Slide 1 — Tiêu đề

#### Nội dung

- Tên project: _Football Match Probability Prediction — Total Goals_
- Tên người trình bày, môn học, ngày
- Context: Machine Learning, Football

#### Nội dung chi tiết

**Câu chuyện cốt lõi:** Từ ~110k trận bóng đá đa giải Kaggle (2019–2021), chúng ta xây pipeline ML dự đoán **tổng số bàn thắng** mỗi trận — dựa trên phong độ gần đây của hai đội (10 trận gần nhất) và thông tin trận đấu, với ứng dụng thực tế cho betting analytics, fantasy, và là bước đệm cho dự đoán xác suất W/D/L (Win/Draw/Loss — Thắng/Hòa/Thua).

**Điểm nhấn cần truyền tải (preview toàn bộ bài):**

- Bài toán được định nghĩa rõ, có baseline so sánh
- Feature engineering có lý do (không "ném hết vào model")
- Chọn model phù hợp bản chất dữ liệu (Poisson, không Linear Regression thuần)
- Validation time-based — tránh leakage
- Kết quả thật, kèm hạn chế thẳng thắn (R² thấp là bình thường với bóng đá)

**Gợi ý visual:** Ảnh sân bóng hoặc biểu đồ phân phối bàn thắng (từ EDA notebook).

#### Speaker note

**Timing:** 0:00 – 0:30 (~30 giây)

**Nói gì:**

- Chào hội đồng / lớp. Hôm nay em trình bày nhánh **Total Goals** trong project _Football Match Probability Prediction_.
- Bài toán: dự đoán **tổng số bàn thắng** mỗi trận dựa trên phong độ gần đây của hai đội và thông tin trận — dữ liệu từ 110.938 trận bóng đá đa giải Kaggle (2019–2021).
- Context: môn Machine Learning, hướng ứng dụng World Cup 2026.

**Gợi ý chuyển slide:**

> "Trước khi đi vào kỹ thuật, em xin phép nói rõ vấn đề và mục tiêu của bài toán."

**Lưu ý:**

- Không dành quá 30 giây cho slide tiêu đề.
- Nếu có ảnh sân bóng / histogram phân phối bàn thắng — chỉ cần nhắc một câu: "Phân phối bàn thắng lệch phải, em sẽ quay lại ở phần EDA."

---

### Slide 2 — Vấn đề & mục tiêu

#### Nội dung

- **Vấn đề:** Dự đoán tổng số bàn thắng mỗi trận từ phong độ gần đây của hai đội và thông tin trận đấu
- **Tại sao quan trọng:** Over/Under betting, fantasy, input cho mô hình W/D/L
- **Mục tiêu cụ thể:** MAE thấp hơn baseline; pipeline reproducible

#### Nội dung chi tiết

**Tại sao cần giải quyết bài toán này:**

- Over/under betting và fantasy lineup cần expected goals trước trận
- Total goals là bài regression đơn giản hơn để validate pipeline trước khi mở rộng sang classification W/D/L
- Là bước đệm trong ecosystem project Football Match Probability Prediction

| Thành phần | Chi tiết                                                         |
| ---------- | ---------------------------------------------------------------- |
| **Input**  | Phong độ gần đây (10 trận gần nhất mỗi đội) + thông tin trận đấu |
| **Target** | `total_goals = home_goals + away_goals` (parse từ cột `score`)   |
| **Output** | `output/preds_test.csv` — cột `id`, `total_goals_pred`           |
| **Metric** | MAE, RMSE, R² trên valid set (20% cuối theo `match_date`)        |

**Không nói:** Chi tiết implementation — giữ ở mức business/ML problem.

#### Speaker note

**Timing:** 0:30 – 1:30 (~1 phút)

**Nói gì:**

- **Vấn đề:** Dựa trên phong độ gần đây của hai đội và thông tin trận, ta muốn ước lượng tổng số bàn trước khi trận diễn ra — ví dụ over/under 2.5, fantasy lineup, hoặc làm input cho mô hình W/D/L sau này.
- **Tại sao quan trọng:** Betting analytics và fantasy cần expected goals; đây cũng là bài regression đơn giản hơn để validate pipeline trước khi mở rộng sang classification.
- **Mục tiêu cụ thể:**
  - Beat baseline (predict mean mọi trận) về MAE.
  - Xây pipeline **reproducible** — người khác chạy lại được bằng Run All notebook.

**Gợi ý chuyển slide:**

> "Để làm được điều đó, trước hết cần hiểu dữ liệu đầu vào."

**Tránh:**

- Không đi sâu implementation ở slide này.
- Không hứa "dự đoán chính xác từng trận".

---

### Slide 3 — Dữ liệu

#### Nội dung

- Nguồn: lịch sử trận đấu đa giải Kaggle **2019–2021**
- Quy mô: 110.938 train, 72.711 test
- Cấu trúc: static features + 10 trận lịch sử mỗi đội
- Target: parse `score` → `total_goals`

#### Nội dung chi tiết

**Nguồn:** Bộ dataset Kaggle chuẩn (4 file trong `dataset/`), phạm vi thời gian **2019–2021** (train: 12/2019–05/2021; test: 05/2021–11/2021).

| File                                  | Quy mô       | Ghi chú                      |
| ------------------------------------- | ------------ | ---------------------------- |
| `dataset/train.csv`                   | 110,938 trận | Features + lịch sử           |
| `dataset/train_target_and_scores.csv` | 110,938      | `id`, `score` (format `H-A`) |
| `dataset/test.csv`                    | 72,711 trận  | Không có target              |

**Visual:** Bảng schema đơn giản; histogram phân phối `total_goals` (mean ≈ 2.8).

#### Speaker note

**Timing:** 1:30 – 3:00 (~1,5 phút)

**Nói gì:**

- **Nguồn:** Bộ dataset Kaggle chuẩn — lịch sử trận đấu đa giải **2019–2021** (train: 12/2019–05/2021; test: 05/2021–11/2021).
- **Quy mô:** 110.938 trận train (có target), 72.711 trận test (không có target).
- **Cấu trúc mỗi dòng:** thông tin trận đấu + **phong độ 10 trận gần nhất** của mỗi đội (home/away) — goals for/against, home rate, cup rate, rest days...
- **Target:** Parse cột `score` dạng `H-A` → `total_goals = home_goals + away_goals`.
- **Output cuối:** `output/preds_test.csv` với cột `id`, `total_goals_pred`.

**Gợi ý chuyển slide:**

> "Nhìn nhanh phân phối target — đây là lý do em chọn model count data, không phải regression thường."

**Visual (nếu có):**

- Chỉ vào histogram: mean total goals ≈ **2.80** (từ baseline trong metrics).
- Bảng schema đơn giản: id, match_date, league_id, features lịch sử, score.

---

### Slide 4 — EDA highlights

#### Nội dung

- Phân phối `total_goals`: lệch phải, mode quanh 2–3 bàn
- % trận cup vs league
- Missing rate các cột lịch sử (nếu có)
- Date range: train 12/2019–05/2021; valid = 20% cuối (02–05/2021)

#### Nội dung chi tiết

**Thông điệp:** Dữ liệu count, không Gaussian — ảnh hưởng lựa chọn model.

- Phân phối `total_goals`: lệch phải (right-skewed), mode quanh **2–3 bàn** — đa số trận ít bàn, thỉnh thoảng có trận bùng nổ 5–7 bàn
- Cup vs league: tỷ lệ trận cup khác league — có flag `is_cup` trong features
- Missing: một số cột rest days có missing — xử lý impute median **chỉ trên train** (slide leakage)
- Thời gian: train 12/2019–05/2021; valid = **20% cuối** theo `match_date` (02–05/2021)
- Baseline mean total goals ≈ **2.80** (từ `output/metrics.json`)

#### Speaker note

**Timing:** 3:00 – 4:30 (~1,5 phút)

**Nói gì:**

- **Phân phối `total_goals`:** Lệch phải (right-skewed), mode quanh **2–3 bàn** — đa số trận ít bàn, thỉnh thoảng có trận bùng nổ 5–7 bàn.
- **Cup vs league:** Tỷ lệ trận cup khác league — em có flag `is_cup` trong features.
- **Missing:** Một số cột rest days có missing — xử lý impute median **chỉ trên train** (sẽ nói ở slide leakage).
- **Thời gian:** Train 12/2019–05/2021; valid = **20% cuối** theo `match_date` (02–05/2021).

**Thông điệp chính:**

> "Target là **count data**, không Gaussian. Điều này ảnh hưởng trực tiếp đến lựa chọn Poisson thay vì Linear Regression thuần."

**Gợi ý chuyển slide:**

> "Từ dữ liệu thô, em engineered 18 features có chủ đích."

---

### Slide 5 — Feature engineering

#### Nội dung

- Sơ đồ: _10 trận lịch sử → aggregate stats → 18 features_
- 4 nhóm feature (side stats, aggregate, league encoding, flags)
- **Quyết định thiết kế:** Bỏ win/draw/points vì không predict số bàn

#### Nội dung chi tiết

| Nhóm            | Features                                                         | Lý do chọn                                    |
| --------------- | ---------------------------------------------------------------- | --------------------------------------------- |
| Side stats (×2) | avg goals for/against, goal diff, home rate, cup rate, rest days | Phản ánh phong độ ghi bàn & phòng thủ gần đây |
| Aggregate       | sum_avg_goals_for, sum_avg_goals_against                         | Tổng hợp sức tấn công/phòng thủ hai đội       |
| League          | league_goal_rate (mean-encoding, train-only)                     | Mỗi giải có nhịp bàn khác nhau                |
| Flags           | is_cup, missing rest days                                        | Cup thường khác league; xử lý missing         |

**Cố ý loại bỏ:** `win_rate`, `draw_rate`, `points_per_game`, rating, coach — không liên quan trực tiếp số bàn.

**Visual:** Bảng 18 features hoặc mindmap 4 nhóm.

**Slide backup — 18 features (nếu bị hỏi sâu):**

| #   | Feature                    | Nhóm            |
| --- | -------------------------- | --------------- |
| 1   | `is_cup`                   | Flags           |
| 2   | `home_missing_rest_days`   | Flags           |
| 3   | `away_missing_rest_days`   | Flags           |
| 4   | `home_avg_goals_for`       | Side stats      |
| 5   | `away_avg_goals_for`       | Side stats      |
| 6   | `home_avg_goals_against`   | Side stats      |
| 7   | `away_avg_goals_against`   | Side stats      |
| 8   | `home_avg_goal_diff`       | Side stats      |
| 9   | `away_avg_goal_diff`       | Side stats      |
| 10  | `home_hist_play_home_rate` | Side stats      |
| 11  | `away_hist_play_home_rate` | Side stats      |
| 12  | `home_hist_cup_rate`       | Side stats      |
| 13  | `away_hist_cup_rate`       | Side stats      |
| 14  | `home_days_since_last`     | Side stats      |
| 15  | `away_days_since_last`     | Side stats      |
| 16  | `sum_avg_goals_for`        | Aggregate       |
| 17  | `sum_avg_goals_against`    | Aggregate       |
| 18  | `league_goal_rate`         | League encoding |

#### Speaker note

**Timing:** 4:30 – 6:00 (~1,5 phút)

**Nói gì:**

- **Luồng:** 10 trận lịch sử mỗi đội → aggregate stats → **18 features**.
- **4 nhóm:**
  1. **Side stats (×2):** avg goals for/against, goal diff, home rate, cup rate, rest days — phản ánh phong độ ghi bàn & phòng thủ gần đây.
  2. **Aggregate:** `sum_avg_goals_for`, `sum_avg_goals_against` — tổng hợp sức tấn công/phòng thủ hai đội.
  3. **League:** `league_goal_rate` — mean-encoding theo giải (mỗi giải nhịp bàn khác nhau).
  4. **Flags:** `is_cup`, missing rest days.
- **Quyết định thiết kế quan trọng:** Em **bỏ** `win_rate`, `draw_rate`, `points_per_game`, rating, coach — vì chúng phản ánh kết quả trận, không trực tiếp số bàn. Một đội thắng 1-0 và 5-0 đều 3 điểm nhưng total goals khác.

**Gợi ý chuyển slide:**

> "Feature xong rồi — vấn đề tiếp theo là làm sao train/valid mà không leak tương lai."

---

### Slide 6 — Tránh leakage

#### Nội dung

- Time-based split: 80% cũ train, 20% mới valid
- `league_goal_rate`: mean-encoding **chỉ trên train fold**
- `rest_days` impute median **chỉ trên train fold**
- Không dùng `score` làm feature

#### Nội dung chi tiết

**Pipeline (anti-leakage):**

```
Load & merge train + scores
    → Parse total_goals
    → Feature engineering (18 features)
    → Time-based split (80/20 theo match_date)
    → Baseline (mean) vs PoissonRegressor
    → Full refit trên toàn train → predict test
    → Ghi metrics.json + preds_test.csv
```

- **Time-based split:** 80% trận cũ → train (88.751), 20% trận mới → valid (22.187). Không shuffle ngẫu nhiên.
- **`league_goal_rate`:** Mean `total_goals` theo `league_id` tính **chỉ trên train fold**. League lạ ở valid/test fallback global mean train.
- **`rest_days`:** Impute median **chỉ trên train fold** (home ≈ 6.93 ngày, away ≈ 6.94 ngày).
- **Không dùng `score` làm feature** — đó chính là target.

**Thông điệp:** Thể hiện hiểu ML production, không chỉ fit model.

#### Speaker note

**Timing:** 6:00 – 7:00 (~1 phút)

**Nói gì:**

- **Time-based split:** 80% trận cũ → train, 20% trận mới → valid. Không shuffle ngẫu nhiên — mô phỏng deploy thực tế.
- **`league_goal_rate`:** Mean `total_goals` theo `league_id` tính **chỉ trên train fold**. League lạ ở valid/test fallback global mean train.
- **`rest_days`:** Impute median **chỉ trên train fold** (home ≈ 6.93 ngày, away ≈ 6.94 ngày).
- **Không dùng `score` làm feature** — đó chính là target.

**Thông điệp chính:**

> "Em không chỉ fit model — em thiết kế validation để thể hiện hiểu ML production và tránh leakage."

**Gợi ý chuyển slide:**

> "Với setup này, em so sánh baseline và model chính."

---

### Slide 7 — Lựa chọn model

#### Nội dung

- **Baseline:** Predict mean total_goals mọi trận
- **Model chính:** `PoissonRegressor` + `StandardScaler`
- **Tại sao Poisson, không Linear Regression:**
  - Target là count (≥ 0)
  - Poisson model log-rate, output luôn non-negative
  - Linear có thể predict âm → cần clip thủ công

#### Nội dung chi tiết

- **Baseline:** Predict **mean total_goals** (≈ 2.80) cho mọi trận — MAE 1.406 trên valid.
- **Model chính:** `PoissonRegressor` + `StandardScaler` trước khi fit.
- **Tại sao Poisson, không Linear Regression:**
  - Target là **count** (0, 1, 2, 3...) — luôn ≥ 0
  - Poisson model log-rate → output luôn non-negative
  - Linear có thể predict âm → phải clip thủ công, giả định phân phối liên tục không phù hợp

**Visual:** So sánh 2 cột Baseline vs Poisson.

#### Speaker note

**Timing:** 7:00 – 8:00 (~1 phút)

**Nói gì:**

- **Baseline:** Predict **mean total_goals** (≈ 2.80) cho mọi trận — MAE 1.406 trên valid.
- **Model chính:** `PoissonRegressor` + `StandardScaler` trước khi fit.
- **Tại sao Poisson, không Linear Regression:**
  - Target là **count** (0, 1, 2, 3...) — luôn ≥ 0.
  - Poisson model log-rate → output luôn non-negative.
  - Linear có thể predict âm → phải clip thủ công, giả định phân phối liên tục không phù hợp.

**Gợi ý chuyển slide:**

> "Kết quả trên valid set — số lấy trực tiếp từ `metrics.json`."

---

### Slide 8 — Kết quả

#### Nội dung

|      | Baseline | Poisson   |
| ---- | -------- | --------- |
| MAE  | 1.406    | **1.362** |
| RMSE | 1.755    | **1.700** |
| R²   | —        | 0.050     |

**Diễn giải MAE 1.36:** Trung bình lệch ~1.4 bàn/trận — với mean 2.8 bàn, đây là cải thiện có ý nghĩa nhưng chưa "đoán chính xác từng trận".

#### Nội dung chi tiết

**Kết quả (từ `output/metrics.json`):**

| Metric | Baseline (mean) | PoissonRegressor |
| ------ | --------------- | ---------------- |
| MAE    | 1.406           | **1.362**        |
| RMSE   | 1.755           | **1.700**        |
| R²     | —               | **0.050**        |

**Diễn giải:** Model beat baseline ~3% MAE. R² ≈ 0.05 nghĩa là bóng đá vốn khó dự đoán; signal có nhưng yếu — đây là điểm trung thực cần nói trong thuyết trình.

- Valid set: 22.187 trận; train fold: 88.751 trận
- **Visual:** Bar chart so sánh MAE; scatter predicted vs actual (nếu có từ notebook)

#### Speaker note

**Timing:** 8:00 – 9:30 (~1,5 phút)

**Nói gì — đọc bảng metric (không làm tròn sai):**

|      | Baseline  | Poisson   |
| ---- | --------- | --------- |
| MAE  | **1.406** | **1.362** |
| RMSE | **1.755** | **1.700** |
| R²   | —         | **0.050** |

- **Diễn giải MAE 1.362:** Trung bình lệch ~1.4 bàn/trận. Với mean 2.8 bàn, đây là cải thiện **~3%** so baseline — có ý nghĩa nhưng chưa "đoán đúng từng trận".
- **R² ≈ 0.05:** Bóng đá vốn nhiều yếu tố ngẫu nhiên (VAR, thẻ đỏ, penalty) không có trong data. Signal có nhưng yếu — em nói thẳng, không che.
- **Valid set:** 22.187 trận; train fold 88.751 trận.

**Gợi ý chuyển slide:**

> "Sau khi chọn model, em post-process prediction và ghi output."

---

### Slide 9 — Post-processing & output

#### Nội dung

- Clip prediction vào `[0, p99(train)]` — tránh outlier blowout
- Full refit trên toàn labeled train trước khi predict test
- Output: `metrics.json`, `preds_test.csv`

#### Nội dung chi tiết

- **Clip prediction** vào `[0, p99(train)]` — p99 ≈ **8.0 bàn** — tránh outlier hiếm (7-0, 8-1) kéo prediction quá cao
- **Full refit:** Sau khi chọn hyperparameter trên train/valid, refit Poisson trên **toàn bộ 110.938 trận labeled** trước khi predict test
- **Artifacts:**
  - `output/metrics.json` — metric và metadata pipeline
  - `output/preds_test.csv` — prediction cho ~72k trận test

**Demo ngắn (optional):** 3–5 dòng `preds_test.csv` trên slide.

#### Speaker note

**Timing:** 9:30 – 10:15 (~45 giây)

**Nói gì:**

- **Clip prediction** vào `[0, p99(train)]` — p99 ≈ **8.0 bàn** — tránh outlier hiếm (7-0, 8-1) kéo prediction quá cao.
- **Full refit:** Sau khi chọn hyperparameter trên train/valid, refit Poisson trên **toàn bộ 110.938 trận labeled** trước khi predict test.
- **Artifacts:**
  - `output/metrics.json` — metric và metadata pipeline.
  - `output/preds_test.csv` — prediction cho ~72k trận test.

**Demo ngắn (optional):**

- Hiện 3–5 dòng `preds_test.csv`: id + total_goals_pred (số thập phân, ví dụ 2.7, 3.1).

**Gợi ý chuyển slide:**

> "Toàn bộ pipeline nằm trong một notebook — ai cũng chạy lại được."

---

### Slide 10 — Pipeline & reproducibility

#### Nội dung

- Notebook `total_goals_linear_regression_solution.ipynb` — Run All
- Self-contained, không import external script
- Config: `DATA_DIR`, `OUT_DIR`, `VALID_RATIO=0.2`, `RANDOM_STATE=42`

#### Nội dung chi tiết

**Artifacts trong repo:**

| File                                           | Vai trò khi thuyết trình           |
| ---------------------------------------------- | ---------------------------------- |
| `total_goals_linear_regression_solution.ipynb` | Demo live / screenshot pipeline    |
| `total_goals_linear_regression_plan.md`        | Tham chiếu thiết kế                |
| `output/metrics.json`                          | Số liệu chính xác cho slide metric |
| `output/preds_test.csv`                        | Ví dụ prediction                   |

- Notebook: `total_goals_linear_regression_solution.ipynb` — **Run All** từ đầu đến cuối
- **Self-contained:** Không import script ngoài repo; config rõ ràng: `DATA_DIR`, `OUT_DIR`, `VALID_RATIO = 0.2`, `RANDOM_STATE = 42`
- Người khác clone repo, chạy notebook → nhận cùng `metrics.json` và `preds_test.csv`

**Thông điệp:** Người khác chạy lại được, không phải "magic notebook".

#### Speaker note

**Timing:** 10:15 – 11:00 (~45 giây)

**Nói gì:**

- Notebook: `total_goals_linear_regression_solution.ipynb` — **Run All** từ đầu đến cuối.
- **Self-contained:** Không import script ngoài repo; config rõ ràng:
  - `DATA_DIR`, `OUT_DIR`
  - `VALID_RATIO = 0.2`
  - `RANDOM_STATE = 42`
- Người khác clone repo, chạy notebook → nhận cùng `metrics.json` và `preds_test.csv`.

**Thông điệp chính:**

> "Không phải magic notebook — mọi bước có thể audit và reproduce."

**Gợi ý chuyển slide:**

> "Trước khi kết luận, em thừa nhận hạn chế và hướng cải thiện."

---

### Slide 11 — Hạn chế & hướng cải thiện

#### Nội dung

| Hạn chế          | Hướng cải thiện                                        |
| ---------------- | ------------------------------------------------------ |
| R² thấp (~0.05)  | Thêm feature (xG, lineup, weather); model phức tạp hơn |
| Chỉ 18 features  | Feature selection / SHAP để hiểu contribution          |
| Poisson đơn giản | Negative Binomial, gradient boosting                   |
| Chưa ensemble    | Kết hợp với LightGBM tabular (như nhánh W/D/L)         |

**Không tránh:** Thừa nhận model chưa tốt cho từng trận cụ thể.

#### Nội dung chi tiết

- Model chưa tốt cho từng trận cụ thể — phù hợp expected value, không phải "chắc" over/under
- R² thấp là bình thường với bóng đá; quan trọng là beat baseline và pipeline reproducible
- Roadmap: xG, LightGBM regression, rolling windows 3/5/10, ensemble với nhánh W/D/L

#### Speaker note

**Timing:** 11:00 – 11:45 (~45 giây)

**Nói gì:**

| Hạn chế          | Hướng cải thiện                               |
| ---------------- | --------------------------------------------- |
| R² thấp (~0.05)  | Thêm xG, lineup, weather; model phức tạp hơn  |
| Chỉ 18 features  | Feature selection / SHAP để hiểu contribution |
| Poisson đơn giản | Negative Binomial, gradient boosting          |
| Chưa ensemble    | Kết hợp LightGBM tabular (như nhánh W/D/L)    |

- **Thẳng thắn:** Model chưa tốt cho từng trận cụ thể — phù hợp expected value, không phải "chắc" over/under.

**Gợi ý chuyển slide:**

> "Tóm lại ba điểm chính và em mở phần hỏi đáp."

---

### Slide 12 — Kết luận & Q&A

#### Nội dung

- Tóm 3 điểm: (1) bài toán rõ, (2) pipeline reproducible, (3) Poisson beat baseline
- Liên kết tương lai: total goals → input cho W/D/L probability
- Mở Q&A — xem `prepare_questions.md`

#### Nội dung chi tiết

**Kết luận 3 điểm:**

1. **Bài toán rõ:** Dự đoán tổng bàn mỗi trận từ phong độ gần đây và thông tin trận; đo MAE/RMSE/R².
2. **Pipeline reproducible:** Time-based split, anti-leakage, notebook Run All.
3. **Poisson beat baseline:** MAE 1.362 vs 1.406 — signal yếu nhưng có; là nền cho W/D/L probability sau này.

**Script tổng hợp theo phút (12 phút):**

| Phút  | Slide | Tóm tắt                                                          |
| ----- | ----- | ---------------------------------------------------------------- |
| 0–1   | 1–2   | Hook: "Bóng đá khó dự đoán — nhưng ta vẫn có thể beat baseline." |
| 1–3   | 3–4   | Data story: ~111k train, ~73k test, count data không Gaussian    |
| 3–5   | 5–6   | 18 features; time split 80/20, anti-leakage                      |
| 5–7   | 7–8   | Baseline vs Poisson; MAE 1.362, R² 0.050                         |
| 7–9   | 9–10  | Clip p99, full refit, notebook reproducible                      |
| 9–11  | 11    | Hạn chế thẳng thắn, roadmap                                      |
| 11–12 | 12    | Tóm 3 điểm, mở Q&A                                               |

#### Speaker note

**Timing:** 11:45 – 12:00 (~15 giây) + Q&A 5–8 phút

**Nói gì (kết luận 3 điểm):**

1. **Bài toán rõ:** Dự đoán tổng bàn mỗi trận từ phong độ gần đây và thông tin trận; đo MAE/RMSE/R².
2. **Pipeline reproducible:** Time-based split, anti-leakage, notebook Run All.
3. **Poisson beat baseline:** MAE 1.362 vs 1.406 — signal yếu nhưng có; là nền cho W/D/L probability sau này.

**Mở Q&A:**

> "Em xin mở phần hỏi đáp. Cảm ơn mọi người đã lắng nghe."

**Ôn Q&A:** Đọc `prepare_questions.md` — ít nhất 3 câu "khó" (Q2, Q5, Q6).

---

## Hướng dẫn trình bày — Nên chia sẻ vs không nên

### Nên chia sẻ

- Định nghĩa bài toán và metric đánh giá
- Lý do chọn Poisson (count data)
- Time-based validation và anti-leakage
- Số liệu thật từ `metrics.json`
- Quyết định loại bỏ feature (win_rate, points...)
- Demo notebook chạy end-to-end
- Hạn chế và roadmap cải thiện

### Không nên (hoặc chỉ mention ngắn)

- Chi tiết 180+ cột raw history — quá kỹ thuật, gây mất tập trung
- Toàn bộ code feature engineering trên slide
- So sánh với SOTA betting models (không có benchmark)
- Hứa accuracy cao — dữ liệu không support
- Nhánh W/D/L LightGBM (trừ khi được hỏi — đó là bài toán khác)

---

## Checklist trước ngày thuyết trình

- [ ] Chạy **Run All** notebook, chụp screenshot output metrics
- [ ] Chuẩn bị histogram `total_goals` từ EDA cell (slide 3–4)
- [ ] (Optional) Scatter predicted vs actual trên valid set (slide 8)
- [ ] Copy số từ `metrics.json` — **không làm tròn sai** (MAE 1.362, RMSE 1.700, R² 0.050)
- [ ] Rehearse Q&A slide 12 — đọc 12 câu trong `prepare_questions.md`, ít nhất 3 câu "khó" (Q2, Q5, Q6)
- [ ] Chuẩn bị 1 slide backup: danh sách 18 features đầy đủ (slide 5 — Nội dung chi tiết)
- [ ] Kiểm tra thời lượng ≤ **15 phút**
- [ ] Đối chiếu speaker notes với slide deck thực tế (`presentation_assets/slides.md`)

---

## Tài liệu tham chiếu trong repo

```
presentation_plan.md                      ← file này (outline + chi tiết + speaker note)
prepare_questions.md                      ← Q&A Q1–Q12
total_goals_linear_regression_plan.md     ← implementation plan
total_goals_linear_regression_solution.ipynb
output/metrics.json
output/preds_test.csv
presentation_assets/slides.md             ← slide deck Marp
football_match_probability_implementation_plan.md  ← nhánh W/D/L (mention only)
```
