# Câu hỏi có thể gặp — Total Goals + Bonus W/D/L

> **Mục đích:** Ôn nhanh Q&A trước khi thuyết trình. Speaker script và nội dung slide nằm trong `presentation_plan.md`.
>
> **Số liệu tham chiếu:**
> - Total Goals: `output/metrics.json` (Poisson MAE 1.362, RMSE 1.700, R² 0.050)
> - Bonus W/D/L: `probability_time_series_plan.md` (OOF Log-Loss ensemble **1.005**, Accuracy ~48.9%, Balanced Accuracy ~42.1%)

---

## Q1: Tại sao dùng Poisson thay vì Linear Regression?

**Gợi ý trả lời:** Target `total_goals` là biến đếm (0, 1, 2, 3...). Linear Regression có thể predict giá trị âm và giả định phân phối liên tục. Poisson model phù hợp count data, output qua hàm log nên luôn ≥ 0. Vẫn scale feature bằng StandardScaler trước Poisson để ổn định hội tụ.

---

## Q2: R² = 0.05 — model có vô dụng không?

**Gợi ý trả lời:** R² thấp phản ánh bản chất bóng đá: nhiều yếu tố ngẫu nhiên (VAR, thẻ đỏ, penalty) không có trong data. Quan trọng hơn là MAE 1.362 < baseline 1.406 — model học được signal. Trong betting, beat baseline đã có giá trị.

---

## Q3: Tại sao không dùng win_rate / points_per_game?

**Gợi ý trả lời:** Win/draw/loss phản ánh kết quả trận, không trực tiếp số bàn. Một đội thắng 1-0 và thắng 5-0 đều 3 điểm nhưng total goals khác. Feature engineering tập trung goals for/against — gần target hơn.

---

## Q4: Validation time-based hay K-Fold?

**Gợi ý trả lời:** Time-based. Dữ liệu bóng đá có thứ tự thời gian; K-Fold shuffle có thể leak tương lai vào quá khứ. 20% cuối theo `match_date` mô phỏng deploy thực tế hơn.

---

## Q5: `league_goal_rate` có leakage không?

**Gợi ý trả lời:** Không, nếu tính mean `total_goals` theo `league_id` **chỉ trên train fold**. League lạ ở valid/test fallback về global mean train. Đây là mean-encoding chuẩn với time split.

---

## Q6: MAE 1.36 nghĩa là gì trong thực tế?

**Gợi ý trả lời:** Trung bình dự đoán lệch 1.36 bàn so với thực tế. Ví dụ predict 2.8, thực tế có thể 1, 2, 3, 4... Với over/under line 2.5, model cho expected value chứ không "chắc" under/over.

---

## Q7: Tại sao clip prediction ở p99?

**Gợi ý trả lời:** Tránh outlier hiếm (trận 7-0, 8-1) kéo prediction quá cao. p99 trên train ≈ 8.0 bàn — hợp lý với phân phối thực tế.

---

## Q8: Có thể dùng LightGBM / XGBoost không?

**Gợi ý trả lời:** Có, và đó là hướng cải thiện. Hiện chọn Poisson làm baseline interpretable, chạy nhanh, phù hợp count data. Project cũng có nhánh W/D/L (Win/Draw/Loss — Thắng/Hòa/Thua) dùng LightGBM — có thể mở rộng sang total goals sau.

---

## Q9: Feature nào quan trọng nhất?

**Gợi ý trả lời:** Nhóm `sum_avg_goals_for`, `sum_avg_goals_against`, và `league_goal_rate` thường có ý nghĩa nhất — phản ánh xu hướng ghi bàn hai đội và đặc thù giải. Nên bổ sung feature importance plot nếu có thời gian (Poisson coefficients hoặc permutation importance).

---

## Q10: Pipeline có chạy lại được không?

**Gợi ý trả lời:** Có. Notebook self-contained, `Run All` từ đầu. Output ghi vào `output/metrics.json` và `output/preds_test.csv`. Config cố định `RANDOM_STATE=42`.

---

## Q11: Total goals liên quan gì đến W/D/L (Win/Draw/Loss — Thắng/Hòa/Thua) prediction?

**Gợi ý trả lời:** Cùng ecosystem project. Total goals là regression đơn giản hơn, làm nền tảng feature engineering và validation strategy. W/D/L dùng classification với LightGBM, metric log-loss — phức tạp hơn, đang là hướng mở rộng.

---

## Q12: Nếu có thêm thời gian, ưu tiên cải thiện gì?

**Gợi ý trả lời:** (1) Thêm rolling window 3/5/10 như nhánh W/D/L, (2) thử LightGBM regression, (3) hyperparameter tuning Poisson `alpha`, (4) phân tích residual theo league/cup.

---

## Q13: Tại sao dùng Log-Loss thay vì Accuracy cho W/D/L?

**Gợi ý trả lời:** Competition Kaggle yêu cầu nộp **xác suất** 3 lớp (`home`, `draw`, `away`), không chỉ nhãn cứng. Log-Loss đánh giá chất lượng phân phối xác suất — phạt mạnh khi gán xác suất thấp cho kết quả thật. Accuracy chỉ xét `argmax`, bỏ qua mức độ tự tin. Ví dụ: dự đoán `[0.36, 0.34, 0.30]` khi thật là `draw` — sai Accuracy (argmax = home) nhưng Log-Loss không quá tệ vì vẫn gán xác suất đáng kể cho draw.

---

## Q14: Tại sao ensemble LightGBM + CatBoost?

**Gợi ý trả lời:** Hai thuật toán GBDT xử lý tabular khác nhau — LightGBM nhanh với feature số, CatBoost xử lý categorical native tốt hơn. OOF Log-Loss: LightGBM **1.023**, CatBoost **1.005**; blend tìm trọng số trên OOF đạt **1.005** — cải thiện so uniform baseline **1.099**. Ensemble robust hơn single model khi hai model bổ sung lỗi khác nhau.

---

## Q15: Draw recall chỉ ~5.7% — model có hỏng không?

**Gợi ý trả lời:** Không hỏng về mục tiêu **nộp xác suất**. Lớp `draw` hiếm và khó phân biệt; mô hình thiên về `home` (recall home ~80%) nên `argmax` hiếm chọn draw. Log-Loss vẫn cải thiện vì model gán một phần xác suất cho draw. Nếu mục tiêu sản phẩm là **hiển thị nhãn draw**, cần thêm class weight, focal loss, hoặc metric Balanced Accuracy — đó là hướng cải thiện tiếp theo.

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
