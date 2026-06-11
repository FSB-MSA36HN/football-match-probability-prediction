# Speaker Notes — Dự đoán tổng số bàn thắng (Total Goals)

> **Thời lượng:** 12 phút trình bày + 5–8 phút Q&A  
> **Đối tượng:** Giảng viên / hội đồng ML / đồng nghiệp kỹ thuật  
> **Tham chiếu slide:** Outline §2 trong `presentation_plan_total_goals.md`  
> **Cập nhật số liệu:** `output/metrics.json` (Poisson MAE 1.362, RMSE 1.700, R² 0.050)

---

## Hướng dẫn sử dụng

- Mỗi slide có **timing đề xuất**, **bullet nói** (đọc hoặc paraphrase), và **gợi ý chuyển slide**.
- Giữ giọng **trung thực, có căn cứ** — đặc biệt khi nói về R² thấp.
- Nếu slide deck thực tế khác outline, chỉnh bullet cho khớp visual; nội dung kỹ thuật giữ nguyên.

---

## Slide 1 — Tiêu đề

**Timing:** 0:00 – 0:30 (~30 giây)

### Nói gì

- Chào hội đồng / lớp. Hôm nay em trình bày nhánh **Total Goals** trong project *Football Match Probability Prediction*.
- Bài toán: dự đoán **tổng số bàn thắng** mỗi trận dựa trên phong độ gần đây của hai đội và thông tin trận — dữ liệu từ 110.938 trận bóng đá đa giải Kaggle (2019–2021).
- Context: môn Machine Learning, hướng ứng dụng World Cup 2026.

### Gợi ý chuyển slide

> "Trước khi đi vào kỹ thuật, em xin phép nói rõ vấn đề và mục tiêu của bài toán."

### Lưu ý

- Không dành quá 30 giây cho slide tiêu đề.
- Nếu có ảnh sân bóng / histogram phân phối bàn thắng — chỉ cần nhắc một câu: "Phân phối bàn thắng lệch phải, em sẽ quay lại ở phần EDA."

---

## Slide 2 — Vấn đề & mục tiêu

**Timing:** 0:30 – 1:30 (~1 phút)

### Nói gì

- **Vấn đề:** Dựa trên phong độ gần đây của hai đội và thông tin trận, ta muốn ước lượng tổng số bàn trước khi trận diễn ra — ví dụ over/under 2.5, fantasy lineup, hoặc làm input cho mô hình W/D/L sau này.
- **Tại sao quan trọng:** Betting analytics và fantasy cần expected goals; đây cũng là bài regression đơn giản hơn để validate pipeline trước khi mở rộng sang classification.
- **Mục tiêu cụ thể:**
  - Beat baseline (predict mean mọi trận) về MAE.
  - Xây pipeline **reproducible** — người khác chạy lại được bằng Run All notebook.

### Gợi ý chuyển slide

> "Để làm được điều đó, trước hết cần hiểu dữ liệu đầu vào."

### Tránh

- Không đi sâu implementation ở slide này.
- Không hứa "dự đoán chính xác từng trận".

---

## Slide 3 — Dữ liệu

**Timing:** 1:30 – 3:00 (~1,5 phút)

### Nói gì

- **Nguồn:** Bộ dataset Kaggle chuẩn — lịch sử trận đấu đa giải **2019–2021** (train: 12/2019–05/2021; test: 05/2021–11/2021).
- **Quy mô:** 110.938 trận train (có target), 72.711 trận test (không có target).
- **Cấu trúc mỗi dòng:** thông tin trận đấu + **phong độ 10 trận gần nhất** của mỗi đội (home/away) — goals for/against, home rate, cup rate, rest days...
- **Target:** Parse cột `score` dạng `H-A` → `total_goals = home_goals + away_goals`.
- **Output cuối:** `output/preds_test.csv` với cột `id`, `total_goals_pred`.

### Gợi ý chuyển slide

> "Nhìn nhanh phân phối target — đây là lý do em chọn model count data, không phải regression thường."

### Visual (nếu có)

- Chỉ vào histogram: mean total goals ≈ **2.80** (từ baseline trong metrics).
- Bảng schema đơn giản: id, match_date, league_id, features lịch sử, score.

---

## Slide 4 — EDA highlights

**Timing:** 3:00 – 4:30 (~1,5 phút)

### Nói gì

- **Phân phối `total_goals`:** Lệch phải (right-skewed), mode quanh **2–3 bàn** — đa số trận ít bàn, thỉnh thoảng có trận bùng nổ 5–7 bàn.
- **Cup vs league:** Tỷ lệ trận cup khác league — em có flag `is_cup` trong features.
- **Missing:** Một số cột rest days có missing — xử lý impute median **chỉ trên train** (sẽ nói ở slide leakage).
- **Thời gian:** Train 12/2019–05/2021; valid = **20% cuối** theo `match_date` (02–05/2021).

### Thông điệp chính

> "Target là **count data**, không Gaussian. Điều này ảnh hưởng trực tiếp đến lựa chọn Poisson thay vì Linear Regression thuần."

### Gợi ý chuyển slide

> "Từ dữ liệu thô, em engineered 18 features có chủ đích."

---

## Slide 5 — Feature engineering

**Timing:** 4:30 – 6:00 (~1,5 phút)

### Nói gì

- **Luồng:** 10 trận lịch sử mỗi đội → aggregate stats → **18 features**.
- **4 nhóm:**
  1. **Side stats (×2):** avg goals for/against, goal diff, home rate, cup rate, rest days — phản ánh phong độ ghi bàn & phòng thủ gần đây.
  2. **Aggregate:** `sum_avg_goals_for`, `sum_avg_goals_against` — tổng hợp sức tấn công/phòng thủ hai đội.
  3. **League:** `league_goal_rate` — mean-encoding theo giải (mỗi giải nhịp bàn khác nhau).
  4. **Flags:** `is_cup`, missing rest days.

- **Quyết định thiết kế quan trọng:** Em **bỏ** `win_rate`, `draw_rate`, `points_per_game`, rating, coach — vì chúng phản ánh kết quả trận, không trực tiếp số bàn. Một đội thắng 1-0 và 5-0 đều 3 điểm nhưng total goals khác.

### Gợi ý chuyển slide

> "Feature xong rồi — vấn đề tiếp theo là làm sao train/valid mà không leak tương lai."

---

## Slide 6 — Tránh leakage

**Timing:** 6:00 – 7:00 (~1 phút)

### Nói gì

- **Time-based split:** 80% trận cũ → train, 20% trận mới → valid. Không shuffle ngẫu nhiên — mô phỏng deploy thực tế.
- **`league_goal_rate`:** Mean `total_goals` theo `league_id` tính **chỉ trên train fold**. League lạ ở valid/test fallback global mean train.
- **`rest_days`:** Impute median **chỉ trên train fold** (home ≈ 6.93 ngày, away ≈ 6.94 ngày).
- **Không dùng `score` làm feature** — đó chính là target.

### Thông điệp chính

> "Em không chỉ fit model — em thiết kế validation để thể hiện hiểu ML production và tránh leakage."

### Gợi ý chuyển slide

> "Với setup này, em so sánh baseline và model chính."

---

## Slide 7 — Lựa chọn model

**Timing:** 7:00 – 8:00 (~1 phút)

### Nói gì

- **Baseline:** Predict **mean total_goals** (≈ 2.80) cho mọi trận — MAE 1.406 trên valid.
- **Model chính:** `PoissonRegressor` + `StandardScaler` trước khi fit.
- **Tại sao Poisson, không Linear Regression:**
  - Target là **count** (0, 1, 2, 3...) — luôn ≥ 0.
  - Poisson model log-rate → output luôn non-negative.
  - Linear có thể predict âm → phải clip thủ công, giả định phân phối liên tục không phù hợp.

### Gợi ý chuyển slide

> "Kết quả trên valid set — số lấy trực tiếp từ `metrics.json`."

---

## Slide 8 — Kết quả

**Timing:** 8:00 – 9:30 (~1,5 phút)

### Nói gì

Đọc bảng metric (không làm tròn sai):

| | Baseline | Poisson |
|--|----------|---------|
| MAE | **1.406** | **1.362** |
| RMSE | **1.755** | **1.700** |
| R² | — | **0.050** |

- **Diễn giải MAE 1.362:** Trung bình lệch ~1.4 bàn/trận. Với mean 2.8 bàn, đây là cải thiện **~3%** so baseline — có ý nghĩa nhưng chưa "đoán đúng từng trận".
- **R² ≈ 0.05:** Bóng đá vốn nhiều yếu tố ngẫu nhiên (VAR, thẻ đỏ, penalty) không có trong data. Signal có nhưng yếu — em nói thẳng, không che.
- **Valid set:** 22.187 trận; train fold 88.751 trận.

### Gợi ý chuyển slide

> "Sau khi chọn model, em post-process prediction và ghi output."

### Visual (nếu có)

- Bar chart so sánh MAE baseline vs Poisson.
- Scatter predicted vs actual trên valid (nếu có từ notebook).

---

## Slide 9 — Post-processing & output

**Timing:** 9:30 – 10:15 (~45 giây)

### Nói gì

- **Clip prediction** vào `[0, p99(train)]` — p99 ≈ **8.0 bàn** — tránh outlier hiếm (7-0, 8-1) kéo prediction quá cao.
- **Full refit:** Sau khi chọn hyperparameter trên train/valid, refit Poisson trên **toàn bộ 110.938 trận labeled** trước khi predict test.
- **Artifacts:**
  - `output/metrics.json` — metric và metadata pipeline.
  - `output/preds_test.csv` — prediction cho ~72k trận test.

### Demo ngắn (optional)

- Hiện 3–5 dòng `preds_test.csv`: id + total_goals_pred (số thập phân, ví dụ 2.7, 3.1).

### Gợi ý chuyển slide

> "Toàn bộ pipeline nằm trong một notebook — ai cũng chạy lại được."

---

## Slide 10 — Pipeline & reproducibility

**Timing:** 10:15 – 11:00 (~45 giây)

### Nói gì

- Notebook: `total_goals_linear_regression_solution.ipynb` — **Run All** từ đầu đến cuối.
- **Self-contained:** Không import script ngoài repo; config rõ ràng:
  - `DATA_DIR`, `OUT_DIR`
  - `VALID_RATIO = 0.2`
  - `RANDOM_STATE = 42`
- Người khác clone repo, chạy notebook → nhận cùng `metrics.json` và `preds_test.csv`.

### Thông điệp chính

> "Không phải magic notebook — mọi bước có thể audit và reproduce."

### Gợi ý chuyển slide

> "Trước khi kết luận, em thừa nhận hạn chế và hướng cải thiện."

---

## Slide 11 — Hạn chế & hướng cải thiện

**Timing:** 11:00 – 11:45 (~45 giây)

### Nói gì

| Hạn chế | Hướng cải thiện |
|---------|-----------------|
| R² thấp (~0.05) | Thêm xG, lineup, weather; model phức tạp hơn |
| Chỉ 18 features | Feature selection / SHAP để hiểu contribution |
| Poisson đơn giản | Negative Binomial, gradient boosting |
| Chưa ensemble | Kết hợp LightGBM tabular (như nhánh W/D/L) |

- **Thẳng thắn:** Model chưa tốt cho từng trận cụ thể — phù hợp expected value, không phải "chắc" over/under.

### Gợi ý chuyển slide

> "Tóm lại ba điểm chính và em mở phần hỏi đáp."

---

## Slide 12 — Kết luận & Q&A

**Timing:** 11:45 – 12:00 (~15 giây) + Q&A

### Nói gì (kết luận 3 điểm)

1. **Bài toán rõ:** Dự đoán tổng bàn mỗi trận từ phong độ gần đây và thông tin trận; đo MAE/RMSE/R².
2. **Pipeline reproducible:** Time-based split, anti-leakage, notebook Run All.
3. **Poisson beat baseline:** MAE 1.362 vs 1.406 — signal yếu nhưng có; là nền cho W/D/L probability sau này.

### Mở Q&A

> "Em xin mở phần hỏi đáp. Cảm ơn mọi người đã lắng nghe."

---

## Script tổng hợp theo phút (12 phút)

| Phút | Slide | Tóm tắt nội dung nói |
|------|-------|----------------------|
| 0–1 | 1–2 | Hook: "Bóng đá khó dự đoán — nhưng ta vẫn có thể beat baseline." Giới thiệu bài toán total goals, mục tiêu MAE + reproducibility. |
| 1–3 | 3–4 | Data story: ~111k train, ~73k test, parse score → total_goals. EDA: phân phối lệch phải, mode 2–3 bàn, count data không Gaussian. |
| 3–5 | 5–6 | 18 features / 4 nhóm; bỏ win_rate vì không predict số bàn. Time split 80/20, league encoding & impute chỉ trên train — anti-leakage. |
| 5–7 | 7–8 | Baseline mean vs PoissonRegressor + StandardScaler. Kết quả: MAE 1.362, RMSE 1.700, R² 0.050 — beat baseline ~3%, thừa nhận R² thấp. |
| 7–9 | 9–10 | Clip [0, p99≈8], full refit 110k trận, output metrics.json + preds_test.csv. Notebook self-contained, RANDOM_STATE=42. |
| 9–11 | 11 | Hạn chế: R² thấp, 18 features, Poisson đơn giản. Hướng: xG, LightGBM, ensemble. |
| 11–12 | 12 | Tóm 3 điểm, liên kết W/D/L, mở Q&A. |

---

## Q&A — 12 câu hỏi thường gặp

### Q1: Tại sao dùng Poisson thay vì Linear Regression?

**Trả lời ngắn:** Target là biến đếm (0, 1, 2...). Linear có thể predict âm và giả định phân phối liên tục. Poisson phù hợp count data, output qua log-rate luôn ≥ 0. Em vẫn scale feature bằng StandardScaler trước Poisson để ổn định hội tụ.

---

### Q2: R² = 0.05 — model có vô dụng không?

**Trả lời ngắn:** R² thấp phản ánh bản chất bóng đá — nhiều yếu tố ngẫu nhiên không có trong data. Quan trọng hơn: MAE 1.362 < baseline 1.406 — model học được signal. Trong betting, beat baseline đã có giá trị.

---

### Q3: Tại sao không dùng win_rate / points_per_game?

**Trả lời ngắn:** Win/draw/loss phản ánh kết quả trận, không trực tiếp số bàn. Thắng 1-0 và 5-0 đều 3 điểm nhưng total goals khác. Feature tập trung goals for/against — gần target hơn.

---

### Q4: Validation time-based hay K-Fold?

**Trả lời ngắn:** Time-based. Dữ liệu bóng đá có thứ tự thời gian; K-Fold shuffle có thể leak tương lai vào quá khứ. 20% cuối theo `match_date` mô phỏng deploy thực tế hơn.

---

### Q5: `league_goal_rate` có leakage không?

**Trả lời ngắn:** Không, nếu tính mean `total_goals` theo `league_id` **chỉ trên train fold**. League lạ ở valid/test fallback về global mean train. Đây là mean-encoding chuẩn với time split.

---

### Q6: MAE 1.36 nghĩa là gì trong thực tế?

**Trả lời ngắn:** Trung bình dự đoán lệch 1.36 bàn so với thực tế. Ví dụ predict 2.8, thực tế có thể 1, 2, 3, 4... Với over/under line 2.5, model cho expected value, không "chắc" under/over.

---

### Q7: Tại sao clip prediction ở p99?

**Trả lời ngắn:** Tránh outlier hiếm (trận 7-0, 8-1) kéo prediction quá cao. p99 trên train ≈ 8.0 bàn — hợp lý với phân phối thực tế.

---

### Q8: Có thể dùng LightGBM / XGBoost không?

**Trả lời ngắn:** Có — đó là hướng cải thiện. Hiện chọn Poisson làm baseline interpretable, chạy nhanh, phù hợp count data. Project có nhánh W/D/L dùng LightGBM — có thể mở rộng sang total goals sau.

---

### Q9: Feature nào quan trọng nhất?

**Trả lời ngắn:** Nhóm `sum_avg_goals_for`, `sum_avg_goals_against`, và `league_goal_rate` thường có ý nghĩa nhất — phản ánh xu hướng ghi bàn hai đội và đặc thù giải. Có thể bổ sung coefficient plot hoặc permutation importance nếu được hỏi sâu.

---

### Q10: Pipeline có chạy lại được không?

**Trả lời ngắn:** Có. Notebook self-contained, Run All từ đầu. Output ghi vào `output/metrics.json` và `output/preds_test.csv`. Config cố định `RANDOM_STATE=42`.

---

### Q11: Total goals liên quan gì đến W/D/L prediction?

**Trả lời ngắn:** Cùng ecosystem project. Total goals là regression đơn giản hơn — nền tảng cho feature engineering và validation strategy. W/D/L dùng classification với LightGBM, metric log-loss — phức tạp hơn, đang là hướng mở rộng.

---

### Q12: Nếu có thêm thời gian, ưu tiên cải thiện gì?

**Trả lời ngắn:** (1) Rolling window 3/5/10 như nhánh W/D/L, (2) thử LightGBM regression, (3) tune `alpha` của Poisson, (4) phân tích residual theo league/cup.

---

## Checklist trước ngày thuyết trình

Dùng checklist này khi rehearse — tick từng mục trước khi lên sân khấu:

- [ ] Chạy **Run All** notebook, chụp screenshot output metrics
- [ ] Chuẩn bị histogram `total_goals` từ EDA cell (slide 3–4)
- [ ] (Optional) Scatter predicted vs actual trên valid set (slide 8)
- [ ] Copy số từ `metrics.json` — **không làm tròn sai** (MAE 1.362, RMSE 1.700, R² 0.050)
- [ ] Rehearse Q&A slide 11–12 — đọc 12 câu trên ít nhất 3 câu "khó" (Q2, Q5, Q6)
- [ ] Chuẩn bị 1 slide backup: danh sách 18 features đầy đủ (nếu bị hỏi sâu)
- [ ] Kiểm tra thời lượng ≤ **15 phút** (dùng script § trên)
- [ ] Đối chiếu speaker notes với slide deck thực tế khi [THA-504](/THA/issues/THA-504) hoàn thành

---

## Slide backup — 18 features (nếu bị hỏi sâu)

| # | Feature | Nhóm |
|---|---------|------|
| 1 | `is_cup` | Flags |
| 2 | `home_missing_rest_days` | Flags |
| 3 | `away_missing_rest_days` | Flags |
| 4 | `home_avg_goals_for` | Side stats |
| 5 | `away_avg_goals_for` | Side stats |
| 6 | `home_avg_goals_against` | Side stats |
| 7 | `away_avg_goals_against` | Side stats |
| 8 | `home_avg_goal_diff` | Side stats |
| 9 | `away_avg_goal_diff` | Side stats |
| 10 | `home_hist_play_home_rate` | Side stats |
| 11 | `away_hist_play_home_rate` | Side stats |
| 12 | `home_hist_cup_rate` | Side stats |
| 13 | `away_hist_cup_rate` | Side stats |
| 14 | `home_days_since_last` | Side stats |
| 15 | `away_days_since_last` | Side stats |
| 16 | `sum_avg_goals_for` | Aggregate |
| 17 | `sum_avg_goals_against` | Aggregate |
| 18 | `league_goal_rate` | League encoding |

---

## Tài liệu tham chiếu

- `presentation_plan_total_goals.md` — outline slide, script, Q&A gốc
- `total_goals_linear_regression_solution.ipynb` — pipeline demo
- `output/metrics.json` — số liệu chính xác
- `output/preds_test.csv` — ví dụ prediction
