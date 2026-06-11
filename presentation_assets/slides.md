---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-size: 28px; }
  h1 { color: #1a5276; }
  h2 { color: #2874a6; }
  table { font-size: 22px; }
  .columns { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
---

<!-- _class: lead -->
# Football Match Probability Prediction
## Total Goals — Dự đoán tổng số bàn thắng

**Machine Learning · Phân tích & dự đoán World Cup 2026**

Thaycacac · Tháng 6/2026

| Phút | Người | Slides |
|------|-------|--------|
| 0:00–3:00 | **Anh Đức** | 1–3 |
| 3:00–8:00 | **Hòa** | 4–7 |
| 8:00–10:45 | **Hiệp** | 8, 9, 11 |
| 10:45–14:45 | **Hải** | Bonus B1–B4 |
| 14:45–15:00 | **Anh Đức** | 12 |

<!--
Người nói: Anh Đức
Timing: 0:00–0:30 (~30 giây)
Hook: Pipeline ML phục vụ phân tích & dự đoán WC 2026 — không trình bày kết quả dự đoán WC.
-->

---

## Vấn đề & mục tiêu

**Vấn đề:** Dự đoán **tổng số bàn thắng** mỗi trận từ phong độ gần đây của hai đội và thông tin trận đấu

**Tại sao quan trọng:**
- Nền tảng cho **phân tích & dự đoán World Cup 2026**
- Over/Under betting analytics · Fantasy football
- Input cho mô hình W/D/L (Thắng/Hòa/Thua)

**Mục tiêu:**
- MAE thấp hơn baseline (predict mean)
- Pipeline **reproducible** — Run All notebook

<!--
Người nói: Anh Đức
Timing: 0:30–1:30 (~1 phút)
-->

---

## Dữ liệu

**Phạm vi 2019–2026** — phục vụ mô hình WC 2026 *(không chia sẻ kết quả dự đoán WC)*

| Giai đoạn | Phạm vi | Vai trò |
|-----------|---------|---------|
| 2019–2021 | ~110k train / ~73k test | Huấn luyện & validate (số liệu buổi thuyết trình) |
| 2022–2025 | Extended dataset | Cập nhật phong độ, chuẩn bị WC |
| 2026 | World Cup | **Mục tiêu dự đoán** — không trình bày output |

<div class="columns">
<div>

| Nhóm cột | Ví dụ | Ý nghĩa |
|----------|-------|---------|
| Metadata | `match_date`, `league_id`, `is_cup` | Thông tin trận |
| Lịch sử (×10) | `history_goal_*`, `rating_*` | 10 trận gần nhất mỗi đội |

</div>
<div>

![width:360px](dataset_preview.png)

*Preview dataset — `dataset_preview.png`*

</div>
</div>

<!--
Người nói: Anh Đức
Timing: 1:30–3:00 (~1,5 phút)
Ảnh preview: scripts/export_dataset_preview.py → dataset_preview.png
-->

---

## EDA highlights

**EDA (Exploratory Data Analysis — Phân tích khám phá dữ liệu)**

- **Phân phối `total_goals`:** Lệch phải, mode quanh **2–3 bàn**
- **Cup vs league:** Flag `is_cup` trong features
- **Missing rest days:** Impute median chỉ trên train fold
- **Time range:** Train 12/2019–05/2021; valid = **20% cuối** (02–05/2021)

> Target là **count data**, không Gaussian → ảnh hưởng lựa chọn model

![width:380px](total_goals_histogram.png)

<!--
Người nói: Hòa
Timing: 3:00–4:30 (~1,5 phút)
Lần đầu viết đầy đủ EDA (Exploratory Data Analysis — Phân tích khám phá dữ liệu).
-->

---

## Feature engineering

**Luồng:** 10 trận lịch sử → aggregate stats → **18 features**

| Nhóm | Ví dụ | Ý nghĩa | Lý do |
|------|-------|---------|-------|
| Side stats (×2) | avg goals for/against, rest days | Phong độ ghi bàn, phòng thủ, lịch nghỉ | Form gần đây |
| Aggregate | sum_avg_goals_for/against | Tổng sức tấn công/phòng thủ | Hai đội cộng hưởng |
| League | league_goal_rate | Nhịp bàn theo giải | Mean-encoding train-only |
| Flags | is_cup, missing rest days | Trận cup; thiếu ngày nghỉ | Xử lý missing |

**Bỏ:** `win_rate`, `draw_rate`, `points_per_game` — không predict số bàn trực tiếp

<!--
Người nói: Hòa
Timing: 4:30–6:00 (~1,5 phút)
-->

---

## Tránh leakage

| Quyết định | Chi tiết |
|------------|----------|
| **Time-based split** | 80% cũ → train, 20% mới → valid |
| **league_goal_rate** | Mean-encoding **chỉ trên train fold** |
| **rest_days impute** | Median **chỉ trên train** (home ≈ 6.93, away ≈ 6.94 ngày) |
| **Không dùng score** | Score là target, không phải feature |

> Thiết kế validation mô phỏng deploy thực tế — không chỉ fit model

<!--
Người nói: Hòa
Timing: 6:00–7:00 (~1 phút)
-->

---

## Lựa chọn model

| | Baseline | PoissonRegressor |
|--|----------|------------------|
| Cách predict | Mean mọi trận (≈ 2.80) | Poisson + StandardScaler |
| Phù hợp count? | Không | **Có** — output luôn ≥ 0 |
| Linear Regression? | Có thể predict âm | Không cần clip thủ công |

**Tại sao Poisson:**
- Target là biến đếm (0, 1, 2, 3…)
- Model log-rate → prediction non-negative
- Phù hợp bản chất dữ liệu bóng đá

<!--
Người nói: Hòa
Timing: 7:00–8:00 (~1 phút)
-->

---

## Kết quả (valid set)

| Metric | Baseline | Poisson |
|--------|----------|---------|
| **MAE** | 1.406 | **1.362** |
| **RMSE** | 1.755 | **1.700** |
| **R²** | — | **0.050** |

**Diễn giải:** Beat baseline ~**3%** MAE. R² thấp phản ánh bóng đá khó dự đoán — signal có nhưng yếu.

<div class="columns">
<div>

![width:340px](mae_comparison.png)

</div>
<div>

![width:340px](pred_vs_actual_scatter.png)

</div>
</div>

<!--
Người nói: Hiệp
Timing: 8:00–9:30 (~1,5 phút)
-->

---

## Post-processing & output

1. **Clip prediction** vào `[0, p99(train)]` — p99 ≈ **8.0 bàn**
2. **Full refit** trên toàn **110.938** trận labeled trước khi predict test
3. **Artifacts:** `output/metrics.json`, `output/preds_test.csv` (~72k dòng)
4. **Reproducible:** notebook Run All — self-contained, `VALID_RATIO=0.2`

**Ví dụ prediction:**

| id | total_goals_pred |
|----|------------------|
| 17761448 | 2.55 |
| 17695487 | 2.44 |
| 17715496 | 2.35 |

<!--
Người nói: Hiệp
Timing: 9:30–10:00 (~30 giây)
Chuyển tiếp: "Trước khi sang phần bonus, em thừa nhận hạn chế..."
-->

---

## Hạn chế & hướng cải thiện

| Hạn chế | Hướng cải thiện |
|---------|-----------------|
| R² thấp (~0.05) | Thêm xG, lineup, weather |
| Chỉ 18 features | Feature selection / SHAP |
| Poisson đơn giản | Negative Binomial, gradient boosting |
| Chưa ensemble | LightGBM tabular (như nhánh W/D/L) |

**Thẳng thắn:** Model phù hợp expected value, chưa tốt cho từng trận cụ thể

<!--
Người nói: Hiệp
Timing: 10:00–10:45 (~45 giây)
Gợi ý chuyển: "Em xin phép trình bày thêm phần bonus — dự đoán xác suất thắng/hòa/thua."
-->

---

## Bonus — Bối cảnh: Tổng bàn → W/D/L

**Phần bonus** — GBDT ensemble, không nằm trong chương trình cơ bản

| Thành phần | Chi tiết |
|------------|----------|
| Bài toán | Phân loại 3 lớp: `home` / `draw` / `away` |
| Đầu ra | Ma trận xác suất `[p_home, p_draw, p_away]` (tổng = 1) |
| Metric | Multi-class **Log-Loss** (không chỉ Accuracy) |
| Liên kết | Total Goals → *có bao nhiêu bàn*; W/D/L → *ai thắng* |

> Ensemble **LightGBM + CatBoost** — vượt baseline uniform / train-prior

<!--
Người nói: Hải
Timing: +0:00 – +0:45 (~45 giây)
-->

---

## Bonus — Feature engineering

**Nguồn:** 10 trận gần nhất mỗi đội → aggregate theo cửa sổ **3 / 5 / 10** trận

| Nhóm | Ví dụ feature | Lý do |
|------|---------------|-------|
| Phong độ | `points_avg_5`, `win_rate_10`, `goals_for_avg_3` | Form gần đây |
| Rating | `rating_diff_avg`, `rating_diff_std_10` | Chênh sức mạnh |
| Bối cảnh | `same_coach_rate_10`, `rest_days_avg_5` | Ổn định HLV, lịch thi đấu |
| Đối chiếu | `diff_points_avg_5`, `venue_form_diff` | Home − away |

**Anti-leakage:** Loại `score` và `target`; sắp xếp theo `match_date`

<!--
Người nói: Hải
Timing: +0:45 – +1:45 (~1 phút)
-->

---

## Bonus — LightGBM + CatBoost & validation

| Chiến lược | Mục đích |
|------------|----------|
| Baseline uniform 1/3 & train-prior | So sánh tối thiểu |
| Stratified **5-Fold OOF** | Đánh giá Log-Loss; tối ưu trọng số ensemble |
| Time holdout 20% cuối | Phát hiện temporal drift |

**Ensemble:** $P = \alpha \cdot P_{\text{LGBM}} + (1-\alpha) \cdot P_{\text{CatBoost}}$

**Hậu xử lý:** Clip + normalize xác suất (tổng = 1)

<!--
Người nói: Hải
Timing: +1:45 – +2:45 (~1 phút)
-->

---

## Bonus — Kết quả OOF & takeaway

| Model | OOF Log-Loss |
|-------|-------------:|
| Uniform 1/3 | 1.099 |
| Train prior | 1.073 |
| LightGBM | 1.023 |
| CatBoost | 1.005 |
| **Ensemble** | **1.005** |

- **Accuracy OOF:** ~48.9% — **Balanced Accuracy:** ~42.1%
- **Thách thức:** Lớp `draw` recall ~5.7% — mô hình thiên về `home`
- **Takeaway:** Log-Loss tốt ≠ dự đoán nhãn `draw` tốt

![width:480px](wdl_logloss_comparison.png)

*Số liệu theo `probability_time_series_plan.md` — OOF evaluation*

<!--
Người nói: Hải
Timing: +2:45 – +3:45 (~1 phút)
-->

---

<!-- _class: lead -->
## Kết luận & Q&A

1. **Bài toán rõ** — regression total goals cho WC 2026; đo MAE/RMSE/R²
2. **Pipeline reproducible** — time split, anti-leakage, notebook Run All
3. **Poisson beat baseline** — MAE **1.362** vs **1.406**
4. **Bonus W/D/L** — GBDT ensemble, Log-Loss **1.005** OOF

**Ecosystem:** Total goals → W/D/L probability (submission Kaggle)

### Cảm ơn — Mở phần hỏi đáp

<!--
Người nói: Anh Đức
Timing: 14:45–15:00 (~15 giây) + Q&A 5–8 phút
-->
