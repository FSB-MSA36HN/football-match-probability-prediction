# predict-the-result-logistic-regression

Dự đoán xác suất **away / draw / home** bằng Multinomial Logistic Regression.

Đọc `../dataset/train.csv`, `../dataset/test.csv`. Feature: `diff_*` (chênh lệch chủ − khách), không dùng rating/coach/league_id.

```bash
python3 main.py
```

Output: `outputs/metrics.json`, `outputs/preds_test.csv`
