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

**Machine Learning · World Cup 2026 context**

Thaycacac · Tháng 6/2026

<!--
Timing: 0:00–0:30 (~30 giây)
Hook: Bóng đá khó dự đoán — nhưng ta vẫn có thể beat baseline.
-->

---

## Vấn đề & mục tiêu

**Vấn đề:** Dự đoán **tổng số bàn thắng** mỗi trận từ phong độ gần đây của hai đội và thông tin trận đấu

**Tại sao quan trọng:**
- Over/Under betting analytics
- Fantasy football
- Input cho mô hình W/D/L (Thắng/Hòa/Thua — hướng mở rộng)

**Mục tiêu:**
- MAE thấp hơn baseline (predict mean)
- Pipeline **reproducible** — Run All notebook

<!--
Timing: 0:30–1:30 (~1 phút)
Không đi sâu implementation; không hứa dự đoán chính xác từng trận.
-->

---

## Dữ liệu

| Thành phần | Chi tiết |
|------------|----------|
| Nguồn | Kaggle — lịch sử trận đa giải **2019–2021** |
| Train | **110.938** trận (12/2019–05/2021, có target) |
| Test | **72.711** trận (05/2021–11/2021, không có target) |
| Cấu trúc | Metadata + **10 trận lịch sử** mỗi đội |
| Target | Parse `score` (H-A) → `total_goals` |

![width:420px](total_goals_histogram.png)

*Mean total goals ≈ **2.80** bàn/trận*

<!--
Timing: 1:30–3:00 (~1,5 phút)
Chỉ vào histogram: phân phối lệch phải, mode 2–3 bàn.
-->

---

## EDA highlights

- **Phân phối `total_goals`:** Lệch phải, mode quanh **2–3 bàn**
- **Cup vs league:** Flag `is_cup` trong features
- **Missing rest days:** Impute median chỉ trên train fold
- **Time range:** Train 12/2019–05/2021; valid = **20% cuối** (02–05/2021)

> Target là **count data**, không Gaussian → ảnh hưởng lựa chọn model

![width:380px](total_goals_histogram.png)

<!--
Timing: 3:00–4:30 (~1,5 phút)
Thông điệp: count data → Poisson, không Linear Regression thuần.
-->

---

## Feature engineering

**Luồng:** 10 trận lịch sử → aggregate stats → **18 features**

| Nhóm | Ví dụ | Lý do |
|------|-------|-------|
| Side stats (×2) | avg goals for/against, rest days | Phong độ ghi bàn & phòng thủ |
| Aggregate | sum_avg_goals_for/against | Tổng sức tấn công/phòng thủ |
| League | league_goal_rate | Mean-encoding theo giải |
| Flags | is_cup, missing rest days | Cup khác league |

**Bỏ:** `win_rate`, `draw_rate`, `points_per_game` — không predict số bàn trực tiếp

<!--
Timing: 4:30–6:00 (~1,5 phút)
Quyết định thiết kế: thắng 1-0 và 5-0 đều 3 điểm nhưng total goals khác.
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
Timing: 6:00–7:00 (~1 phút)
Thể hiện hiểu ML production và anti-leakage.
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
Timing: 7:00–8:00 (~1 phút)
Baseline MAE 1.406 trên valid set.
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
Timing: 8:00–9:30 (~1,5 phút)
Valid: 22.187 trận; train fold: 88.751 trận. Số từ metrics.json.
-->

---

## Post-processing & output

1. **Clip prediction** vào `[0, p99(train)]` — p99 ≈ **8.0 bàn**
2. **Full refit** trên toàn **110.938** trận labeled trước khi predict test
3. **Artifacts:**
   - `output/metrics.json`
   - `output/preds_test.csv` (~72k dòng)

**Ví dụ prediction:**

| id | total_goals_pred |
|----|------------------|
| 17761448 | 2.55 |
| 17695487 | 2.44 |
| 17715496 | 2.35 |

<!--
Timing: 9:30–10:15 (~45 giây)
Clip tránh outlier hiếm (7-0, 8-1) kéo prediction quá cao.
-->

---

## Pipeline & reproducibility

```
Load & merge → parse total_goals → 18 features
  → time split (80/20) → baseline vs Poisson
  → full refit → metrics.json + preds_test.csv
```

- Notebook: `total_goals_linear_regression_solution.ipynb` — **Run All**
- Self-contained, không import script ngoài
- Config: `VALID_RATIO=0.2`, `RANDOM_STATE=42`

> Không phải "magic notebook" — mọi bước audit và reproduce được

<!--
Timing: 10:15–11:00 (~45 giây)
Người khác clone repo, chạy notebook → cùng output.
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
Timing: 11:00–11:45 (~45 giây)
Không tránh thừa nhận hạn chế.
-->

---

<!-- _class: lead -->
## Kết luận & Q&A

1. **Bài toán rõ** — regression total goals, metric MAE/RMSE/R²
2. **Pipeline reproducible** — time split, anti-leakage, Run All
3. **Poisson beat baseline** — MAE **1.362** vs **1.406**

**Tiếp theo:** Total goals → input cho W/D/L probability

### Cảm ơn — Mở phần hỏi đáp

<!--
Timing: 11:45–12:00 (~15 giây) + Q&A 5–8 phút
Tổng trình bày ≤ 12 phút (speaker notes: presentation_plan.md; Q&A: prepare_questions.md)
-->
