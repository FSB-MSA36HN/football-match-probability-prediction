# total_goals_linear_regression

Dự đoán **tổng số bàn** từ `score` trong `../dataset/train_target_and_scores.csv`.

## Model

- **PoissonRegressor** (`sklearn.linear_model`): tổng bàn là count data (0, 1, 2, ...) lệch phải, Poisson khớp bản chất này và luôn dự đoán >= 0 (không cần vá số âm như Linear).
- Dự đoán được clip vào `[0, p99(total_goals)]` để chặn các tỉ số bùng nổ hiếm gặp.

## Feature

- Trung bình lịch sử mỗi đội: `home_*` / `away_*` (`avg_goals_for`, `avg_goals_against`, `avg_goal_diff`, `hist_play_home_rate`, `hist_cup_rate`, `days_since_last`).
- `sum_avg_goals_for`, `sum_avg_goals_against`.
- `league_goal_rate`: **mean-encoding** của `league_id` (trung bình tổng bàn của giải, tính trên train để tránh leakage; giải lạ dùng global mean). Giải khác nhau có mức bàn thắng rất khác (chênh tới ~2.8 bàn/trận).
- **Bỏ** `win_rate`, `draw_rate`, `points_per_game`: tỷ lệ thắng/hòa/điểm không phản ánh số bàn (thắng 1-0 và 5-0 cùng tính là thắng) nên vô nghĩa cho bài tổng bàn.
- Không dùng rating/coach.

## Chạy

```bash
python3 main.py
```

Output: `outputs/metrics.json` (MAE/RMSE/R² của Poisson + baseline), `outputs/wdl_metrics.json` (W/D/L trên valid set), `outputs/preds_test.csv` (model Poisson refit trên toàn bộ train).

## Metric W/D/L (so với kết quả thực tế)

Pipeline **không** dùng log-loss làm metric chính cho bài tổng bàn — metric chính là **MAE / RMSE / R²**. Log-loss chỉ xuất hiện ở phần đánh giá W/D/L khi suy ra xác suất 3 lớp.

Trên **cùng valid split** (20% cuối theo `match_date`):

1. Huấn luyện 2 model Poisson riêng: bàn đội nhà và bàn đội khách.
2. Suy ra xác suất **home / draw / away** bằng mô hình Poisson độc lập (bivariate heuristic).
3. So sánh với nhãn thật `target` từ `train_target_and_scores.csv`.

Báo cáo trong `outputs/wdl_metrics.json`:

| Metric | Mô tả |
|--------|--------|
| **Accuracy** | argmax xác suất W/D/L vs nhãn thật |
| **Confusion matrix** | home / draw / away |
| **Precision / Recall / F1** | theo từng lớp |
| **Log-loss** | metric phụ (chuẩn competition khi có xác suất) |

Baseline so sánh: phân phối prior trên train và majority class (home).

> Notebook `football_match_probability_solution.ipynb` là pipeline riêng cho bài xác suất W/D/L trực tiếp; metric chính ở đó là **multi-class log-loss**, chưa tích hợp script chạy được như `main.py`.
