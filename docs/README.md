# Tài liệu dự án — Football Match Probability Prediction

**Tóm tắt:** Thư mục này giải thích *tại sao* pipeline dự đoán bóng đá được thiết kế như vậy — không chỉ hướng dẫn chạy code. Mỗi tài liệu đọc được độc lập; bạn không cần mở file khác để hiểu nội dung chính.

## Bạn nên đọc gì?

| Tài liệu | Dùng khi nào |
|----------|--------------|
| [total-goals-metrics.md](./total-goals-metrics.md) | Muốn biết **đo lường model bằng gì** (MAE, RMSE, R²) và **đọc số liệu** trong `output/metrics.json` |
| [poisson-vs-linear-regression.md](./poisson-vs-linear-regression.md) | Muốn biết **tại sao chọn PoissonRegressor** thay vì hồi quy tuyến tính thường (OLS) |

## Đọc theo thứ tự gợi ý

1. **Chọn model** → [poisson-vs-linear-regression.md](./poisson-vs-linear-regression.md)
2. **Đánh giá kết quả** → [total-goals-metrics.md](./total-goals-metrics.md)

Số liệu trong cả hai tài liệu lấy từ `output/metrics.json` (valid set, chia theo thời gian).
