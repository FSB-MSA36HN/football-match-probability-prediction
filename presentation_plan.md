# Kế hoạch thuyết trình — Dự đoán tổng số bàn thắng (Total Goals)

## Slide deck (11 slide + 4 slide bonus W/D/L)

## Phân công người nói

| Người | Slides | Nội dung |
|-------|--------|----------|
| **Anh Đức** | 1, 2, 3, 12 | Giới thiệu · Vấn đề & mục tiêu · Dữ liệu · Kết luận & Q&A |
| **Hòa** | 4, 5, 6, 7 | EDA · Feature engineering · Anti-leakage · Chọn model |
| **Hiệp** | 8, 9, 11 | Kết quả · Post-processing · Hạn chế |
| **Hải** | B1–B4 | Bonus W/D/L |

**Timeline (~15 phút + Q&A):**

| Phút | Người | Slides | Tóm tắt |
|------|-------|--------|---------|
| 0:00–3:00 | Anh Đức | 1–3 | Hook WC 2026 + data story |
| 3:00–8:00 | Hòa | 4–7 | EDA → features → leakage → Poisson |
| 8:00–10:45 | Hiệp | 8, 9, 11 | Metrics, output, hạn chế → bonus |
| 10:45–14:45 | Hải | B1–B4 | Bonus W/D/L |
| 14:45–15:00 | Anh Đức | 12 | Kết luận + Q&A |

### Slide 1 — Tiêu đề

**Người nói:** Anh Đức

#### Nội dung

- Tên project: _Football Match Probability Prediction — Total Goals_
- Tên người trình bày, môn học, ngày
- Context: Machine Learning · **World Cup 2026**
- Timeline 4 người nói (bảng trên)

#### Nội dung chi tiết

**Câu chuyện cốt lõi:** Từ lịch sử trận đấu đa giải **2019–2026**, chúng ta xây pipeline ML phục vụ **phân tích và dự đoán mùa World Cup 2026** — bắt đầu với bài regression dự đoán **tổng số bàn thắng** mỗi trận, dựa trên phong độ gần đây của hai đội (10 trận gần nhất) và thông tin trận đấu. Đây là nền tảng kỹ thuật trước khi mở rộng sang xác suất W/D/L (Win/Draw/Loss — Thắng/Hòa/Thua). **Không trình bày kết quả dự đoán WC 2026** trong buổi thuyết trình — chỉ giới thiệu phương pháp và kết quả validate trên tập lịch sử.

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
- Context: môn Machine Learning; **mục tiêu ứng dụng chính là phân tích & dự đoán World Cup 2026**.
- Giới thiệu nhanh timeline 4 người nói (Anh Đức → Hòa → Hiệp → Hải → Anh Đức).

**Gợi ý chuyển slide:**

> "Trước khi đi vào kỹ thuật, em xin phép nói rõ vấn đề và mục tiêu của bài toán."

**Lưu ý:**

- Không dành quá 30 giây cho slide tiêu đề.
- Nếu có ảnh sân bóng / histogram phân phối bàn thắng — chỉ cần nhắc một câu: "Phân phối bàn thắng lệch phải, em sẽ quay lại ở phần EDA."

---

### Slide 2 — Vấn đề & mục tiêu

**Người nói:** Anh Đức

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

**Người nói:** Anh Đức

#### Nội dung

- Nguồn: lịch sử trận đấu đa giải **2019–2026** (phục vụ mô hình WC 2026)
- Quy mô pipeline hiện tại: 110.938 train, 72.711 test (Kaggle 2019–2021)
- Cấu trúc: metadata trận + 10 trận lịch sử mỗi đội (~190 cột)
- Target: parse `score` → `total_goals`
- **Ảnh preview:** `dataset_preview.png` (sample rows / schema visual)

#### Nội dung chi tiết

**Framing WC 2026:** Dữ liệu lịch sử 2019–2026 huấn luyện và validate pipeline; mục tiêu cuối là **dự đoán trận World Cup 2026** — **không chia sẻ kết quả dự đoán WC** trong buổi thuyết trình.

| Giai đoạn | Phạm vi dữ liệu | Vai trò |
| --------- | --------------- | ------- |
| 2019–2021 | Kaggle train/test (~110k / ~73k) | Huấn luyện & validate pipeline total goals (số liệu chính thức buổi thuyết trình) |
| 2022–2025 | Lịch sử bổ sung (extended dataset) | Cập nhật phong độ, pattern giải — chuẩn bị cho WC |
| 2026 | World Cup & giải liên quan | **Mục tiêu dự đoán** — không trình bày output |

**File pipeline hiện tại (`dataset/`):**

| File                                  | Quy mô       | Ghi chú                      |
| ------------------------------------- | ------------ | ---------------------------- |
| `dataset/train.csv`                   | 110,938 trận | Features + lịch sử 10 trận   |
| `dataset/train_target_and_scores.csv` | 110,938      | `id`, `score` (format `H-A`) |
| `dataset/test.csv`                    | 72,711 trận  | Không có target              |

**Bảng nhóm cột chính trong `train.csv` (không liệt kê 180+ cột raw):**

| Nhóm | Ví dụ cột | Ý nghĩa |
| ---- | --------- | ------- |
| Metadata trận | `id`, `home_team_name`, `away_team_name`, `match_date`, `league_name`, `league_id`, `is_cup` | Thông tin trận hiện tại |
| HLV | `home_team_coach_id`, `away_team_coach_id` | Định danh HLV hai đội |
| Lịch sử home (×10) | `home_team_history_match_date_*`, `is_play_home_*`, `goal_*`, `opponent_goal_*`, `rating_*` | 10 trận gần nhất đội nhà |
| Lịch sử away (×10) | `away_team_history_*` (cùng pattern) | 10 trận gần nhất đội khách |

**Visual:** `dataset_preview.png` (placeholder — CTO export); histogram phân phối `total_goals` (mean ≈ 2.8).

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

**Người nói:** Hòa

#### Nội dung

- **EDA (Exploratory Data Analysis — Phân tích khám phá dữ liệu):** bước đầu tiên trước khi model
- Phân phối `total_goals`: lệch phải, mode quanh 2–3 bàn
- % trận cup vs league
- Missing rate các cột lịch sử (nếu có)
- Date range: train 12/2019–05/2021; valid = 20% cuối (02–05/2021)

#### Nội dung chi tiết

**Thông điệp:** EDA giúp hiểu bản chất dữ liệu trước khi chọn model — target là count data, không Gaussian.

- **EDA (Exploratory Data Analysis — Phân tích khám phá dữ liệu):** khám phá phân phối, missing, temporal pattern trước khi feature engineering
- Phân phối `total_goals`: lệch phải (right-skewed), mode quanh **2–3 bàn** — đa số trận ít bàn, thỉnh thoảng có trận bùng nổ 5–7 bàn
- Cup vs league: tỷ lệ trận cup khác league — có flag `is_cup` trong features
- Missing: một số cột rest days có missing — xử lý impute median **chỉ trên train** (slide leakage)
- Thời gian: train 12/2019–05/2021; valid = **20% cuối** theo `match_date` (02–05/2021)
- Baseline mean total goals ≈ **2.80** (từ `output/metrics.json`)

#### Speaker note

**Timing:** 3:00 – 4:30 (~1,5 phút)

**Nói gì:**

- **EDA (Exploratory Data Analysis — Phân tích khám phá dữ liệu):** Bước khám phá dữ liệu trước khi model — xem phân phối, missing, pattern thời gian.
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

**Người nói:** Hòa

#### Nội dung

- Sơ đồ: _10 trận lịch sử → aggregate stats → 18 features_
- 4 nhóm feature (side stats, aggregate, league encoding, flags) — có cột **Ý nghĩa**
- **Quyết định thiết kế:** Bỏ win/draw/points vì không predict số bàn

#### Nội dung chi tiết

| Nhóm            | Features                                                         | Ý nghĩa                                       | Lý do chọn                                    |
| --------------- | ---------------------------------------------------------------- | --------------------------------------------- | --------------------------------------------- |
| Side stats (×2) | avg goals for/against, goal diff, home rate, cup rate, rest days | Phong độ ghi bàn, phòng thủ, sân nhà, lịch nghỉ | Phản ánh phong độ ghi bàn & phòng thủ gần đây |
| Aggregate       | sum_avg_goals_for, sum_avg_goals_against                         | Tổng sức tấn công/phòng thủ hai đội           | Tổng hợp sức tấn công/phòng thủ hai đội       |
| League          | league_goal_rate (mean-encoding, train-only)                     | Nhịp bàn trung bình theo giải                 | Mỗi giải có nhịp bàn khác nhau                |
| Flags           | is_cup, missing rest days                                        | Trận cup; cờ thiếu ngày nghỉ                  | Cup thường khác league; xử lý missing         |

**Cố ý loại bỏ:** `win_rate`, `draw_rate`, `points_per_game`, rating, coach — không liên quan trực tiếp số bàn.

**Visual:** Bảng 18 features hoặc mindmap 4 nhóm.

**Slide backup — 18 features (nếu bị hỏi sâu):**

| #   | Feature                    | Nhóm            | Ý nghĩa |
| --- | -------------------------- | --------------- | ------- |
| 1   | `is_cup`                   | Flags           | Trận cup (1) hay league (0) |
| 2   | `home_missing_rest_days`   | Flags           | Thiếu dữ liệu ngày nghỉ đội nhà |
| 3   | `away_missing_rest_days`   | Flags           | Thiếu dữ liệu ngày nghỉ đội khách |
| 4   | `home_avg_goals_for`       | Side stats      | TB bàn ghi được (10 trận) — đội nhà |
| 5   | `away_avg_goals_for`       | Side stats      | TB bàn ghi được — đội khách |
| 6   | `home_avg_goals_against`   | Side stats      | TB bàn thủng lưới — đội nhà |
| 7   | `away_avg_goals_against`   | Side stats      | TB bàn thủng lưới — đội khách |
| 8   | `home_avg_goal_diff`       | Side stats      | TB hiệu số bàn — đội nhà |
| 9   | `away_avg_goal_diff`       | Side stats      | TB hiệu số bàn — đội khách |
| 10  | `home_hist_play_home_rate` | Side stats      | Tỷ lệ đá sân nhà trong 10 trận |
| 11  | `away_hist_play_home_rate` | Side stats      | Tỷ lệ đá sân nhà — đội khách |
| 12  | `home_hist_cup_rate`       | Side stats      | Tỷ lệ trận cup trong lịch sử |
| 13  | `away_hist_cup_rate`       | Side stats      | Tỷ lệ trận cup — đội khách |
| 14  | `home_days_since_last`     | Side stats      | Số ngày từ trận trước — đội nhà |
| 15  | `away_days_since_last`     | Side stats      | Số ngày từ trận trước — đội khách |
| 16  | `sum_avg_goals_for`        | Aggregate       | Tổng TB bàn ghi hai đội |
| 17  | `sum_avg_goals_against`    | Aggregate       | Tổng TB bàn thủng lưới hai đội |
| 18  | `league_goal_rate`         | League encoding | TB total goals theo giải (train-only) |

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

**Người nói:** Hòa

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

**Người nói:** Hòa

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

**Người nói:** Hiệp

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

**Người nói:** Hiệp

#### Nội dung

- Clip prediction vào `[0, p99(train)]` — tránh outlier blowout
- Full refit trên toàn labeled train trước khi predict test
- Output: `metrics.json`, `preds_test.csv`
- Pipeline reproducible: notebook Run All (1 bullet, không tách slide riêng)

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
- **Reproducible (1 bullet):** Notebook `total_goals_linear_regression_solution.ipynb` — Run All, self-contained (`VALID_RATIO=0.2`).

**Demo ngắn (optional):**

- Hiện 3–5 dòng `preds_test.csv`: id + total_goals_pred (số thập phân, ví dụ 2.7, 3.1).

**Gợi ý chuyển slide:**

> "Trước khi sang phần bonus, em thừa nhận hạn chế và hướng cải thiện."

---

### Slide 11 — Hạn chế & hướng cải thiện

**Người nói:** Hiệp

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

> "Em xin phép trình bày thêm phần bonus — dự đoán xác suất thắng/hòa/thua."

---

## Phần bonus — W/D/L Probability

> **Vị trí:** Sau slide 11, trước slide kết luận & Q&A. **Thời lượng đề xuất:** ~3–4 phút.
>
> **Nguồn số liệu:** `probability_time_series_plan.md` (OOF metrics). Không claim notebook đã chạy live trong buổi thuyết trình chính — ghi chú "theo plan" nếu cần.

### Slide B1 — Bối cảnh bonus: Từ tổng bàn → xác suất W/D/L

**Người nói:** Hải

#### Nội dung

- **Vị trí:** Phần bonus — thuật toán nâng cao (GBDT), không nằm trong chương trình cơ bản
- **Bài toán:** Phân loại 3 lớp — `home` / `draw` / `away`
- **Đầu ra:** Ma trận xác suất `[p_home, p_draw, p_away]` (tổng = 1)
- **Metric chính:** Multi-class **Log-Loss** (không chỉ Accuracy)
- **Liên kết:** Total Goals cho biết *có bao nhiêu bàn*; W/D/L cho biết *ai thắng*

#### Nội dung chi tiết

**Câu chuyện cốt lõi:** Sau khi ước lượng tổng bàn (regression), bước tiếp theo trong ecosystem project là dự đoán **phân phối xác suất kết quả trận** — đúng format submission Kaggle (`id, home, draw, away`).

| Thành phần | Chi tiết |
| ---------- | -------- |
| **Input**  | Metadata trận + chuỗi 10 trận lịch sử mỗi đội (110.938 train / 72.711 test) |
| **Target** | `target` ∈ {home, draw, away} — chỉ có trên train |
| **Output** | `submission.csv` — xác suất 3 lớp; thêm `predicted_result` qua argmax để đánh giá |
| **Metric** | Log-Loss (tối ưu trực tiếp); phụ: Accuracy, Balanced Accuracy, confusion matrix |

**Điểm nhấn "bonus":** Ensemble LightGBM + CatBoost — gradient boosted trees cho dữ liệu tabular có biến categorical, vượt baseline uniform/train-prior.

**Không nói trên slide:** Chi tiết 191 cột raw; hyperparameter từng dòng.

#### Speaker note

**Timing:** +0:00 – +0:45 (~45 giây)

**Nói gì:**

- "Phần chính vừa rồi là regression total goals. Em xin phép trình bày thêm **phần bonus** — dự đoán xác suất thắng/hòa/thua bằng thuật toán GBDT ensemble."
- "Đây là bài **phân loại đa lớp** 3 nhãn; metric đánh giá là **Log-Loss** vì competition yêu cầu xác suất, không chỉ nhãn cứng."
- "Total goals trả lời *có bao nhiêu bàn*; W/D/L trả lời *ai thắng* — hai nhánh bổ sung cho nhau."

**Gợi ý chuyển slide:**

> "Để làm được điều đó, em biến chuỗi 10 trận lịch sử thành feature dạng bảng."

**Lưu ý:** Nhấn mạnh đây là bonus, không claim code đã chạy live trong buổi thuyết trình chính.

---

### Slide B2 — Feature engineering: Chuỗi thời gian → bảng đặc trưng

**Người nói:** Hải

#### Nội dung

- **Nguồn:** 10 trận gần nhất mỗi đội (goal, rating, coach, league, rest days…)
- **Cửa sổ:** Aggregate theo **3 / 5 / 10** trận
- **4 nhóm feature:** Phong độ · Rating · Bối cảnh & ổn định · Đối chiếu Home vs Away
- **Anti-leakage:** Loại `score` và `target` khỏi feature; sắp xếp theo `match_date`

#### Nội dung chi tiết

**Luồng (visual đề xuất):**

```
10 trận lịch sử × 2 đội
  → stats theo window 3/5/10 (points, win/draw/loss rate, goals, rating diff)
  → relative matchup (home − away)
  → missingness flags
  → ma trận feature cho GBDT
```

| Nhóm       | Ví dụ feature                                    | Lý do                          |
| ---------- | -------------------------------------------------- | ------------------------------ |
| Phong độ   | `points_avg_5`, `win_rate_10`, `goals_for_avg_3`   | Form gần đây                   |
| Rating     | `rating_diff_avg`, `rating_diff_std_10`            | Chênh sức mạnh                 |
| Bối cảnh   | `same_coach_rate_10`, `rest_days_avg_5`, `cup_match_rate_10` | Ổn định HLV, lịch thi đấu |
| Đối chiếu  | `diff_points_avg_5`, `venue_form_diff`             | So sánh trực tiếp hai đội      |

**Thông điệp:** Không feed raw sequence vào model — **engineer** thành tabular features có giải thích, phù hợp LightGBM/CatBoost.

#### Speaker note

**Timing:** +0:45 – +1:45 (~1 phút)

**Nói gì:**

- "Mỗi dòng có lịch sử 10 trận cho home và away. Em aggregate theo cửa sổ **3, 5, 10** trận: điểm phong độ, tỷ lệ thắng/hòa/thua, bàn thắng/thua, rating."
- "Quan trọng là nhóm **đối chiếu trực tiếp** — chênh lệch phong độ home minus away — vì bài toán là so sánh hai đội tại một thời điểm."
- "Cột `score` bị loại hoàn toàn để tránh leakage."

**Gợi ý chuyển slide:**

> "Feature xong, em dùng hai mô hình GBDT và gộp ensemble."

---

### Slide B3 — Mô hình: LightGBM + CatBoost & validation

**Người nói:** Hải

#### Nội dung

- **Baseline:** Uniform 1/3 và train-prior (tần suất nhãn train)
- **Model:** `LightGBM` + `CatBoost` (multiclass, metric `multi_logloss`)
- **Validation:** Stratified **5-Fold OOF** + time-based holdout 80/20
- **Ensemble:** Grid search trọng số blend OOF → Log-Loss thấp nhất
- **Hậu xử lý:** Clip + normalize xác suất (tổng = 1)

#### Nội dung chi tiết

**Tại sao GBDT (góc bonus):**

- Xử lý tốt dữ liệu tabular hỗn hợp (số + categorical native)
- Không cần linear assumption như Poisson ở nhánh total goals
- Ensemble hai thuật toán khác nhau → robust hơn single model

**Pipeline validation:**

| Chiến lược              | Mục đích                                              |
| ----------------------- | ----------------------------------------------------- |
| Stratified 5-Fold OOF   | Đánh giá Log-Loss khách quan; tối ưu trọng số ensemble |
| Time holdout 20% cuối   | Phát hiện temporal drift                              |

**Ensemble:**

$$P_{\text{ensemble}} = \alpha \cdot P_{\text{LGBM}} + (1 - \alpha) \cdot P_{\text{CatBoost}}$$

**Không nói:** Toàn bộ bảng hyperparameter — chỉ mention early stopping 200 rounds nếu bị hỏi.

#### Speaker note

**Timing:** +1:45 – +2:45 (~1 phút)

**Nói gì:**

- "Em so sánh với hai baseline đơn giản: xác suất đều 1/3 và phân phối nhãn trên train."
- "Hai model chính: **LightGBM** và **CatBoost** — đều tối ưu Log-Loss, dùng 5-fold stratified để có OOF prediction."
- "Cuối cùng **blend** hai model với trọng số tìm trên OOF — đây là kỹ thuật ensemble nâng cao so với single Poisson ở phần chính."

**Gợi ý chuyển slide:**

> "Kết quả OOF trong plan cho thấy cải thiện rõ so baseline."

---

### Slide B4 — Kết quả, giới hạn & takeaway

**Người nói:** Hải

#### Nội dung

| Model        | OOF Log-Loss |
| ------------ | -----------: |
| Uniform 1/3  |        1.099 |
| Train prior  |        1.073 |
| LightGBM     |        1.023 |
| CatBoost     |        1.005 |
| **Ensemble** |    **1.005** |

- **Accuracy OOF:** ~48.9% — **Balanced Accuracy:** ~42.1%
- **Thách thức:** Lớp `draw` recall ~5.7% — mô hình thiên về `home`
- **Takeaway:** Log-Loss tốt ≠ dự đoán nhãn `draw` tốt; submission vẫn là xác suất

> *Số liệu theo `probability_time_series_plan.md` — OOF evaluation.*

#### Nội dung chi tiết

**Diễn giải Log-Loss (1 câu trên slide):**

> Ensemble giảm Log-Loss từ **1.099** (uniform) xuống **1.005** — phân phối xác suất sát thực tế hơn dự đoán ngẫu nhiên.

**Bảng phụ (nói miệng, không nhồi slide):**

| Actual | Recall OOF |
| ------ | ---------: |
| home   |      80.0% |
| draw   |       5.7% |
| away   |      40.5% |

**Thông điệp trung thực:**

- Accuracy tổng bị inflate bởi lớp `home` phổ biến
- `argmax` hiếm chọn `draw` dù xác suất `draw` có thể > 0
- Phù hợp mục tiêu **nộp xác suất** (Log-Loss), chưa tốt cho **hiển thị nhãn draw**

**Visual đề xuất:** Bar chart Log-Loss (5 cột) — export từ số trong plan; optional confusion matrix mini.

#### Speaker note

**Timing:** +2:45 – +3:45 (~1 phút)

**Nói gì:**

- Đọc bảng Log-Loss — nhấn ensemble **1.005** vs uniform **1.099**.
- "Accuracy ~49% nghe thấp nhưng beat random 33%; vấn đề là **mất cân bằng lớp** — draw gần như không bắt được khi argmax."
- "Điểm quan trọng: competition đánh giá **Log-Loss trên xác suất**, nên output `submission.csv` vẫn có giá trị dù nhãn draw khó."

**Gợi ý chuyển slide:**

> "Tóm lại phần bonus và quay lại kết luận chung / Q&A."

**Lưu ý:** Không hứa số test leaderboard; chỉ trích OOF trong plan.

---

### Slide 12 — Kết luận & Q&A

**Người nói:** Anh Đức

#### Nội dung

- Tóm 4 điểm: (1) bài toán rõ, (2) pipeline reproducible, (3) Poisson beat baseline, (4) bonus W/D/L
- Liên kết ecosystem: total goals → W/D/L probability (GBDT ensemble)
- Mở Q&A — xem `prepare_questions.md` (Q1–Q12 Total Goals + Q13–Q15 bonus W/D/L)

#### Nội dung chi tiết

**Kết luận 4 điểm:**

1. **Bài toán rõ:** Dự đoán tổng bàn mỗi trận từ phong độ gần đây và thông tin trận; đo MAE/RMSE/R².
2. **Pipeline reproducible:** Time-based split, anti-leakage, notebook Run All.
3. **Poisson beat baseline:** MAE 1.362 vs 1.406 — signal yếu nhưng có; là nền cho W/D/L probability sau này.
4. **Bonus W/D/L:** GBDT ensemble (LightGBM + CatBoost), Log-Loss **1.005** OOF — nền cho submission xác suất Kaggle.

**Script tổng hợp theo phút (~15 phút + Q&A):**

| Phút      | Người     | Slide   | Tóm tắt                                                          |
| --------- | --------- | ------- | ---------------------------------------------------------------- |
| 0:00–3:00 | Anh Đức   | 1–3     | Hook WC 2026 + data story                                        |
| 3:00–8:00 | Hòa       | 4–7     | EDA → features → leakage → Poisson                               |
| 8:00–10:45| Hiệp      | 8, 9, 11| Metrics, output, hạn chế → bonus                                 |
| 10:45–14:45| Hải      | B1–B4   | Bonus W/D/L: GBDT ensemble, Log-Loss 1.005 OOF                   |
| 14:45–15:00| Anh Đức  | 12      | Tóm 4 điểm, mở Q&A                                               |

#### Speaker note

**Timing:** 14:45 – 15:00 (~15 giây) + Q&A 5–8 phút

**Nói gì (kết luận 4 điểm):**

1. **Bài toán rõ:** Dự đoán tổng bàn mỗi trận từ phong độ gần đây và thông tin trận; đo MAE/RMSE/R².
2. **Pipeline reproducible:** Time-based split, anti-leakage, notebook Run All.
3. **Poisson beat baseline:** MAE 1.362 vs 1.406 — signal yếu nhưng có; là nền cho W/D/L probability sau này.
4. **Bonus W/D/L:** GBDT ensemble, Log-Loss **1.005** OOF — phù hợp mục tiêu nộp xác suất, không chỉ nhãn cứng.

**Mở Q&A:**

> "Em xin mở phần hỏi đáp. Cảm ơn mọi người đã lắng nghe."

**Ôn Q&A:** Đọc `prepare_questions.md` — Total Goals: ít nhất 3 câu "khó" (Q2, Q5, Q6); bonus W/D/L: Q13–Q15.

---

## Hướng dẫn trình bày — Nên chia sẻ vs không nên

### Nên chia sẻ

- Định nghĩa bài toán và metric đánh giá
- Lý do chọn Poisson (count data)
- Time-based validation và anti-leakage
- Số liệu thật từ `metrics.json`
- Quyết định loại bỏ feature (win_rate, points...)
- (Optional) Demo notebook chạy end-to-end — mention ngắn ở slide 9, không slide riêng
- Hạn chế và roadmap cải thiện
- Phần bonus W/D/L: bài toán, metric Log-Loss, kết quả OOF ensemble (nếu có thời gian)

### Không nên (hoặc chỉ mention ngắn)

- Chi tiết 180+ cột raw history — quá kỹ thuật, gây mất tập trung
- Toàn bộ code feature engineering trên slide
- So sánh với SOTA betting models (không có benchmark)
- Hứa accuracy cao — dữ liệu không support
- Claim notebook W/D/L đã chạy live nếu chưa sync code — dùng số "theo plan"

---

## Checklist trước ngày thuyết trình

- [ ] Chạy **Run All** notebook, chụp screenshot output metrics
- [ ] Chuẩn bị histogram `total_goals` từ EDA cell (slide 3–4)
- [ ] (Optional) Scatter predicted vs actual trên valid set (slide 8)
- [ ] Copy số từ `metrics.json` — **không làm tròn sai** (MAE 1.362, RMSE 1.700, R² 0.050)
- [ ] Rehearse Q&A slide 12 — đọc Q1–Q15 trong `prepare_questions.md`, ít nhất 3 câu "khó" (Q2, Q5, Q6 + Q13, Q14)
- [ ] Chuẩn bị 1 slide backup: danh sách 18 features đầy đủ (slide 5 — Nội dung chi tiết)
- [ ] Rehearse phần bonus B1–B4 (~4 phút); kiểm tra thời lượng tổng ≤ **15 phút** trình bày + Q&A
- [ ] Đối chiếu speaker notes với slide deck thực tế (`presentation_assets/slides.md`)
- [ ] (Bonus) Chuẩn bị bar chart Log-Loss từ số trong `probability_time_series_plan.md` (slide B4)
- [x] Slide 3: `dataset_preview.png` — `scripts/export_dataset_preview.py` ([THA-551](/THA/issues/THA-551))
- [x] Xác nhận không còn slide Pipeline (slide 10 đã bỏ; pptx 11 slide)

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
presentation_assets/dataset_preview.png   ← preview dataset (CTO export)
probability_time_series_plan.md           ← số liệu OOF W/D/L (Log-Loss, recall)
football_match_probability_implementation_plan.md  ← nhánh W/D/L (implementation)
```
