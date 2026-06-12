# football-match-probability-prediction

Dataset Kaggle dùng chung tại `dataset/`. Hai pipeline **độc lập** (mỗi folder tự chứa feature engineering trong `main.py`):

| Folder | Mô tả |
|--------|--------|
| [`predict-the-result-logistic-regression/`](predict-the-result-logistic-regression/) | Dự đoán xác suất **away / draw / home** (Logistic Regression) |
| [`total_goals_linear_regression/`](total_goals_linear_regression/) | Dự đoán **tổng bàn** (Linear Regression) |

## Dataset

- `dataset/train.csv`
- `dataset/train_target_and_scores.csv` (cột `score` — dùng cho total goals)
- `dataset/test.csv`

## Cách chạy

```bash
python3 predict-the-result-logistic-regression/main.py
python3 total_goals_linear_regression/main.py
```

Output mỗi project nằm trong `outputs/` của folder tương ứng.
