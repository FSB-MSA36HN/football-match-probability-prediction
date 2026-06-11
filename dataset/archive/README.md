# Dataset archive

Các file ở đây **không** thuộc bộ dataset Kaggle chuẩn (2019–2021, ~110k train).

- `test_recent.csv` — file thử nghiệm 2 dòng, không dùng trong pipeline.
- `full_train_extended_2019_2026.csv` — bản mở rộng ~206 MB, **không** được đẩy lên GitHub (quá giới hạn 100 MB). Giữ file local nếu cần; không dùng trong pipeline.

Pipeline chính đọc từ `dataset/train.csv`, `dataset/test.csv`, `dataset/train_target_and_scores.csv`.
