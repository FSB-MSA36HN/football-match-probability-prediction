# total_goals_linear_regression

Dự đoán **tổng số bàn** từ `score` trong `../dataset/train_target_and_scores.csv`.

Feature: trung bình **home_*** / **away_***, `sum_avg_goals_for`, `sum_avg_goals_against` (không dùng rating/coach/league_id).

```bash
python3 main.py
```

Output: `outputs/metrics.json`, `outputs/preds_test.csv`
