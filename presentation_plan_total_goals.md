# Kế hoạch thuyết trình — Dự đoán tổng số bàn thắng (Total Goals)

> **Mục đích:** Hướng dẫn board chuẩn bị slide và trình bày bài toán dự đoán tổng số bàn thắng trong project Football Match Probability Prediction (World Cup 2026 context).
>
> **Thời lượng đề xuất:** 12–15 phút trình bày + 5–8 phút Q&A
>
> **Đối tượng nghe:** Giảng viên / hội đồng ML / đồng nghiệp kỹ thuật

---

## 0. Tóm tắt điều hành (CEO framing)

**Câu chuyện cốt lõi:** Từ ~110k trận bóng đá đa giải Kaggle (2019–2021), chúng ta xây pipeline ML dự đoán **tổng số bàn thắng** mỗi trận — dựa trên phong độ gần đây của hai đội (10 trận gần nhất) và thông tin trận đấu, với ứng dụng thực tế cho betting analytics, fantasy, và là bước đệm cho dự đoán xác suất W/D/L.

**Điểm nhấn cần truyền tải:**
- Bài toán được định nghĩa rõ, có baseline so sánh
- Feature engineering có lý do (không "ném hết vào model")
- Chọn model phù hợp bản chất dữ liệu (Poisson, không Linear Regression thuần)
- Validation time-based — tránh leakage
- Kết quả thật, kèm hạn chế thẳng thắn (R² thấp là bình thường với bóng đá)

---

## 1. Phân tích nhanh project (context kỹ thuật)

### 1.1 Bài toán

| Thành phần | Chi tiết |
|------------|----------|
| **Input** | Phong độ gần đây (10 trận gần nhất mỗi đội) + thông tin trận đấu |
| **Target** | `total_goals = home_goals + away_goals` (parse từ cột `score`) |
| **Output** | `output/preds_test.csv` — cột `id`, `total_goals_pred` |
| **Metric** | MAE, RMSE, R² trên valid set (20% cuối theo `match_date`) |

### 1.2 Dữ liệu

**Nguồn:** Bộ dataset Kaggle chuẩn (4 file trong `dataset/`), phạm vi thời gian **2019–2021** (train: 12/2019–05/2021; test: 05/2021–11/2021).

| File | Quy mô | Ghi chú |
|------|--------|---------|
| `dataset/train.csv` | 110,938 trận | Features + lịch sử |
| `dataset/train_target_and_scores.csv` | 110,938 | `id`, `score` (format `H-A`) |
| `dataset/test.csv` | 72,711 trận | Không có target |

### 1.3 Pipeline hiện tại

```
Load & merge train + scores
    → Parse total_goals
    → Feature engineering (18 features)
    → Time-based split (80/20 theo match_date)
    → Baseline (mean) vs PoissonRegressor
    → Full refit trên toàn train → predict test
    → Ghi metrics.json + preds_test.csv
```

### 1.4 Kết quả (từ `output/metrics.json`)

| Metric | Baseline (mean) | PoissonRegressor |
|--------|-----------------|------------------|
| MAE | 1.406 | **1.362** |
| RMSE | 1.755 | **1.700** |
| R² | — | **0.050** |

**Diễn giải:** Model beat baseline ~3% MAE. R² ≈ 0.05 nghĩa là bóng đá vốn khó dự đoán; signal có nhưng yếu — đây là điểm trung thực cần nói trong thuyết trình.

### 1.5 18 features (nhóm logic)

| Nhóm | Features | Lý do chọn |
|------|----------|------------|
| Side stats (×2) | avg goals for/against, goal diff, home rate, cup rate, rest days | Phản ánh phong độ ghi bàn & phòng thủ gần đây |
| Aggregate | sum_avg_goals_for, sum_avg_goals_against | Tổng hợp sức tấn công/phòng thủ hai đội |
| League | league_goal_rate (mean-encoding, train-only) | Mỗi giải có nhịp bàn khác nhau |
| Flags | is_cup, missing rest days | Cup thường khác league; xử lý missing |

**Cố ý loại bỏ:** `win_rate`, `draw_rate`, `points_per_game`, rating, coach — không liên quan trực tiếp số bàn.

### 1.6 Artifacts trong repo

| File | Vai trò khi thuyết trình |
|------|--------------------------|
| `total_goals_linear_regression_solution.ipynb` | Demo live / screenshot pipeline |
| `total_goals_linear_regression_plan.md` | Tham chiếu thiết kế |
| `output/metrics.json` | Số liệu chính xác cho slide metric |
| `output/preds_test.csv` | Ví dụ prediction |

---

## 2. Cấu trúc slide đề xuất (12 slide)

### Slide 1 — Tiêu đề
**Nội dung:**
- Tên project: *Football Match Probability Prediction — Total Goals*
- Tên người trình bày, môn học, ngày
- Context: World Cup 2026 / Machine Learning

**Gợi ý visual:** Ảnh sân bóng hoặc biểu đồ phân phối bàn thắng (từ EDA notebook).

---

### Slide 2 — Vấn đề & mục tiêu
**Nội dung:**
- **Vấn đề:** Dự đoán tổng số bàn thắng mỗi trận từ phong độ gần đây của hai đội và thông tin trận đấu
- **Tại sao quan trọng:** Over/Under betting, fantasy, input cho mô hình W/D/L
- **Mục tiêu cụ thể:** MAE thấp hơn baseline; pipeline reproducible

**Không nói:** Chi tiết implementation — giữ ở mức business/ML problem.

---

### Slide 3 — Dữ liệu
**Nội dung:**
- Nguồn: lịch sử trận đấu đa giải Kaggle **2019–2021**
- Quy mô: 110.938 train, 72.711 test
- Cấu trúc: static features + 10 trận lịch sử mỗi đội
- Target: parse `score` → `total_goals`

**Visual:** Bảng schema đơn giản; histogram phân phối `total_goals` (mean ≈ 2.8).

---

### Slide 4 — EDA highlights
**Nội dung chia sẻ:**
- Phân phối `total_goals`: lệch phải, mode quanh 2–3 bàn
- % trận cup vs league
- Missing rate các cột lịch sử (nếu có)
- Date range: train 12/2019–05/2021; valid = 20% cuối (02–05/2021)

**Thông điệp:** Dữ liệu count, không Gaussian — ảnh hưởng lựa chọn model.

---

### Slide 5 — Feature engineering
**Nội dung:**
- Sơ đồ: *10 trận lịch sử → aggregate stats → 18 features*
- 4 nhóm feature (side stats, aggregate, league encoding, flags)
- **Quyết định thiết kế:** Bỏ win/draw/points vì không predict số bàn

**Visual:** Bảng 18 features hoặc mindmap 4 nhóm.

---

### Slide 6 — Tránh leakage
**Nội dung (quan trọng với hội đồng):**
- Time-based split: 80% cũ train, 20% mới valid
- `league_goal_rate`: mean-encoding **chỉ trên train fold**
- `rest_days` impute median **chỉ trên train fold**
- Không dùng `score` làm feature

**Thông điệp:** Thể hiện hiểu ML production, không chỉ fit model.

---

### Slide 7 — Lựa chọn model
**Nội dung:**
- **Baseline:** Predict mean total_goals mọi trận
- **Model chính:** `PoissonRegressor` + `StandardScaler`
- **Tại sao Poisson, không Linear Regression:**
  - Target là count (≥ 0)
  - Poisson model log-rate, output luôn non-negative
  - Linear có thể predict âm → cần clip thủ công

**Visual:** So sánh 2 cột Baseline vs Poisson.

---

### Slide 8 — Kết quả
**Nội dung (số từ metrics.json):**

| | Baseline | Poisson |
|--|----------|---------|
| MAE | 1.406 | **1.362** |
| RMSE | 1.755 | **1.700** |
| R² | — | 0.050 |

**Diễn giải MAE 1.36:** Trung bình lệch ~1.4 bàn/trận — với mean 2.8 bàn, đây là cải thiện có ý nghĩa nhưng chưa "đoán chính xác từng trận".

**Visual:** Bar chart so sánh MAE; scatter predicted vs actual (nếu có từ notebook).

---

### Slide 9 — Post-processing & output
**Nội dung:**
- Clip prediction vào `[0, p99(train)]` — tránh outlier blowout
- Full refit trên toàn labeled train trước khi predict test
- Output: `metrics.json`, `preds_test.csv`

**Demo ngắn (optional):** 3–5 dòng `preds_test.csv` trên slide.

---

### Slide 10 — Pipeline & reproducibility
**Nội dung:**
- Notebook `total_goals_linear_regression_solution.ipynb` — Run All
- Self-contained, không import external script
- Config: `DATA_DIR`, `OUT_DIR`, `VALID_RATIO=0.2`, `RANDOM_STATE=42`

**Thông điệp:** Người khác chạy lại được, không phải "magic notebook".

---

### Slide 11 — Hạn chế & hướng cải thiện
**Nội dung (thể hiện tư duy phản biện):**

| Hạn chế | Hướng cải thiện |
|---------|-----------------|
| R² thấp (~0.05) | Thêm feature (xG, lineup, weather); model phức tạp hơn |
| Chỉ 18 features | Feature selection / SHAP để hiểu contribution |
| Poisson đơn giản | Negative Binomial, gradient boosting |
| Chưa ensemble | Kết hợp với LightGBM tabular (như nhánh W/D/L) |

**Không tránh:** Thừa nhận model chưa tốt cho từng trận cụ thể.

---

### Slide 12 — Kết luận & Q&A
**Nội dung:**
- Tóm 3 điểm: (1) bài toán rõ, (2) pipeline reproducible, (3) Poisson beat baseline
- Liên kết tương lai: total goals → input cho W/D/L probability
- Mở Q&A

---

## 3. Những gì nên chia sẻ vs không nên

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

## 4. Script nói theo phút (12 phút)

| Phút | Slide | Nói gì |
|------|-------|--------|
| 0–1 | 1–2 | Hook: "Bóng đá khó dự đoán — nhưng ta vẫn có thể beat baseline" |
| 1–3 | 3–4 | Data story: quy mô, phân phối, tại sao count data |
| 3–5 | 5–6 | Feature + leakage — thể hiện rigor |
| 5–7 | 7–8 | Model choice + kết quả — số liệu cụ thể |
| 7–9 | 9–10 | Pipeline demo, reproducibility |
| 9–11 | 11 | Hạn chế thẳng thắn |
| 11–12 | 12 | Kết luận, mở Q&A |

---

## 5. Q&A — Câu hỏi thường gặp & gợi ý trả lời

### Q1: Tại sao dùng Poisson thay vì Linear Regression?
**Trả lời:** Target `total_goals` là biến đếm (0, 1, 2, 3...). Linear Regression có thể predict giá trị âm và giả định phân phối liên tục. Poisson model phù hợp count data, output qua hàm log nên luôn ≥ 0. Chúng ta vẫn scale feature bằng StandardScaler trước Poisson để ổn định hội tụ.

### Q2: R² = 0.05 — model có vô dụng không?
**Trả lời:** R² thấp phản ánh bản chất bóng đá: nhiều yếu tố ngẫu nhiên (VAR, thẻ đỏ, penalty) không có trong data. Quan trọng hơn là MAE 1.362 < baseline 1.406 — model học được signal. Trong betting, beat baseline đã có giá trị.

### Q3: Tại sao không dùng win_rate / points_per_game?
**Trả lời:** Win/draw/loss phản ánh kết quả trận, không trực tiếp số bàn. Một đội thắng 1-0 và thắng 5-0 đều 3 điểm nhưng total goals khác. Feature engineering tập trung goals for/against — gần target hơn.

### Q4: Validation time-based hay K-Fold?
**Trả lời:** Time-based. Dữ liệu bóng đá có thứ tự thời gian; K-Fold shuffle có thể leak tương lai vào quá khứ. 20% cuối theo `match_date` mô phỏng deploy thực tế hơn.

### Q5: `league_goal_rate` có leakage không?
**Trả lời:** Không, nếu tính mean `total_goals` theo `league_id` **chỉ trên train fold**. League lạ ở valid/test fallback về global mean train. Đây là mean-encoding chuẩn với time split.

### Q6: MAE 1.36 nghĩa là gì trong thực tế?
**Trả lời:** Trung bình dự đoán lệch 1.36 bàn so với thực tế. Ví dụ predict 2.8, thực tế có thể 1, 2, 3, 4... Với over/under line 2.5, model cho expected value chứ không "chắc" under/over.

### Q7: Tại sao clip prediction ở p99?
**Trả lời:** Tránh outlier hiếm (trận 7-0, 8-1) kéo prediction quá cao. p99 trên train ≈ 8.0 bàn — hợp lý với phân phối thực tế.

### Q8: Có thể dùng LightGBM / XGBoost không?
**Trả lời:** Có, và đó là hướng cải thiện. Hiện chọn Poisson làm baseline interpretable, chạy nhanh, phù hợp count data. Project cũng có nhánh W/D/L dùng LightGBM — có thể mở rộng sang total goals sau.

### Q9: Feature nào quan trọng nhất?
**Trả lời:** Nhóm `sum_avg_goals_for`, `sum_avg_goals_against`, và `league_goal_rate` thường có ý nghĩa nhất — phản ánh xu hướng ghi bàn hai đội và đặc thù giải. Nên bổ sung feature importance plot nếu có thời gian (Poisson coefficients hoặc permutation importance).

### Q10: Pipeline có chạy lại được không?
**Trả lời:** Có. Notebook self-contained, `Run All` từ đầu. Output ghi vào `output/metrics.json` và `output/preds_test.csv`. Config cố định `RANDOM_STATE=42`.

### Q11: Total goals liên quan gì đến W/D/L prediction?
**Trả lời:** Cùng ecosystem project. Total goals là regression đơn giản hơn, làm nền tảng feature engineering và validation strategy. W/D/L dùng classification với LightGBM, metric log-loss — phức tạp hơn, đang là hướng mở rộng.

### Q12: Nếu có thêm thời gian, ưu tiên cải thiện gì?
**Trả lời:** (1) Thêm rolling window 3/5/10 như nhánh W/D/L, (2) thử LightGBM regression, (3) hyperparameter tuning Poisson `alpha`, (4) phân tích residual theo league/cup.

---

## 6. Checklist trước ngày thuyết trình

- [ ] Chạy `Run All` notebook, chụp screenshot output metrics
- [ ] Chuẩn bị histogram `total_goals` từ EDA cell
- [ ] (Optional) Scatter predicted vs actual trên valid set
- [ ] Copy số từ `metrics.json` — không làm tròn sai
- [ ] Rehearse Q&A slide 11–12
- [ ] Chuẩn bị 1 slide backup: feature list đầy đủ (nếu bị hỏi sâu)
- [ ] Kiểm tra thời lượng ≤ 15 phút

---

## 7. Bước tiếp theo sau khi board duyệt plan

| Bước | Owner đề xuất | Deliverable |
|------|---------------|-------------|
| Tạo slide deck từ outline §2 | Board (hoặc delegate CMO/ContentCreator) | PPTX/Google Slides |
| Tạo biểu đồ EDA từ notebook | CTO | PNG embed vào slide 3–4 |
| Viết speaker notes chi tiết | ContentCreator | Markdown per slide |
| Rehearse & timing | Board | — |

---

## 8. Tài liệu tham chiếu trong repo

```
presentation_plan_total_goals.md          ← file này
total_goals_linear_regression_plan.md     ← implementation plan
total_goals_linear_regression_solution.ipynb
output/metrics.json
output/preds_test.csv
football_match_probability_implementation_plan.md  ← nhánh W/D/L (mention only)
```
