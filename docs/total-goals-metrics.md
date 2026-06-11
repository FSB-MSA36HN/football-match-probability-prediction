# Metric cho bài toán Total Goals

**Tóm tắt:** Dùng **MAE** làm số chính để báo cáo, **RMSE** để bổ sung, **R²** chỉ để nhận biết giới hạn của model. Luôn so sánh với baseline “đoán trung bình mọi trận”. Bộ metric hiện tại trong `output/metrics.json` **phù hợp** — không cần đổi pipeline.

> Chọn model: [poisson-vs-linear-regression.md](./poisson-vs-linear-regression.md)

---

## 1. Bài toán là gì?

Chúng ta dự đoán **tổng số bàn thắng** mỗi trận (`total_goals = home_goals + away_goals`), parse từ cột `score` dạng `2-1`.

- **Loại bài toán:** hồi quy trên dữ liệu đếm — chỉ số nguyên, không âm (0, 1, 2, 3, …)
- **Phân phối thực tế:** lệch phải; trung bình ≈ **2.80** bàn/trận; hay gặp nhất quanh **2–3 bàn**
- **Model:** `PoissonRegressor` + `StandardScaler` (18 features)
- **Kiểm tra:** chia theo thời gian — 20% trận cuối làm valid (**88.751** train / **22.187** valid)
- **File submit:** `output/preds_test.csv`, cột `total_goals_pred` (số thực ≥ 0)

Test set **không có nhãn** → mọi số trong tài liệu này đến từ **valid set** hoặc `output/metrics.json`, không phải leaderboard.

Đây là **hồi quy** (ước lượng số bàn), khác hẳn nhánh dự đoán Thắng/Hòa/Thua (W/D/L) — xem mục 5.

---

## 2. Ba metric chính — dùng thế nào?

### MAE — metric chính

**MAE** (Mean Absolute Error) = *sai số trung bình tính bằng số bàn*.

Ví dụ: MAE **1.362** nghĩa là model sai trung bình khoảng **1.4 bàn/trận**.

**Vì sao chọn MAE:**

- Dễ giải thích cho người không chuyên ML
- Phù hợp dữ liệu đếm; ít bị kéo bởi vài trận bùng nổ (5–7 bàn)
- So baseline rõ ràng: baseline đoán mean (**2.80**) đạt MAE **1.406**; Poisson đạt **1.362** — tốt hơn ~**3%**

### RMSE — metric phụ

**RMSE** (Root Mean Squared Error) cũng đo sai số, nhưng **phạt nặng hơn** khi sai nhiều bàn. Dùng để kiểm tra model có tệ ở trận nhiều bàn hay không. **Không thay** MAE làm số báo cáo chính.

### R² — chỉ để chẩn đoán

**R²** (hệ số xác định) cho biết model giải thích được bao nhiêu phần biến động so với việc luôn đoán trung bình. R² ≈ **0.05** trong bóng đá là **bình thường** — không có nghĩa model vô dụng nếu MAE đã beat baseline. Xem FAQ mục 6.

### Baseline — bắt buộc báo cáo kèm

**Baseline:** với mọi trận valid, luôn đoán **2.80 bàn** (mean trên train).

Nếu model mới không cải thiện MAE so baseline → **không coi là tiến bộ**, dù R² hay metric khác có vẻ khá.

---

## 3. Số liệu thực tế (`output/metrics.json`)

| | Baseline (mean) | PoissonRegressor |
|--|-----------------|------------------|
| **MAE** | 1.406 | **1.362** |
| **RMSE** | 1.755 | **1.700** |
| **R²** | — | **0.050** |

- Mean total goals (train): **2.80**
- Cải thiện MAE: **~3.1%** so baseline
- Valid: **22.187** trận | Train fold: **88.751** trận | Features: **18**

**Cách đọc MAE 1.362:** trung bình lệch ~1.4 bàn/trận. Với mean 2.8 bàn, đây là cải thiện nhỏ nhưng có ý nghĩa — bóng đá nhiễu cao (VAR, thẻ đỏ, penalty không có trong feature).

### Thiết kế hiện tại — điểm tốt

1. Metric khớp bản chất hồi quy, không lẫn với log-loss của W/D/L
2. Có baseline cứng — tránh ảo tưởng từ R² thấp
3. Validation theo thời gian — realistic hơn chia ngẫu nhiên
4. Poisson + MAE/RMSE là cặp phổ biến trong thực tế

### Cần lưu ý (không phải lỗi nghiêm trọng)

1. **R² thấp** dễ bị hiểu nhầm → xem FAQ
2. **`metrics.json` không có Poisson deviance** — MAE được chọn vì dễ đọc; deviance hữu ích khi so sánh nhiều model count (xem mục 4)
3. **Test không có label** → chỉ claim kết quả valid
4. **Predictions là float** (vd. 2.85) trong khi target là số nguyên — chấp nhận được với hồi quy

---

## 4. Metric tùy chọn (chưa cần giai đoạn này)

- **Poisson deviance** — hàm loss khi train Poisson; khớp bản chất dữ liệu đếm, nhưng khó giải thích cho người không kỹ thuật
- **MSLE** — quan tâm sai số tương đối; ít dùng trong football hơn MAE
- **Over/Under 2.5 accuracy** — metric phái sinh cho betting, không phải loss gốc
- **Calibration buckets** — kiểm tra dự đoán có khớp thực tế theo nhóm; hữu ích khi mở rộng sang xác suất tỷ số

**Loss khi train ≠ metric khi đánh giá:** model optimize Poisson deviance khi fit; báo cáo MAE/RMSE trên valid là thực hành chuẩn.

---

## 5. Metric không nên dùng

- **Accuracy** (làm tròn bàn): quá thô — predict 2.4 và 2.6 đều có thể tính "đúng" nếu làm tròn 2
- **Log-loss:** dành cho xác suất phân lớp (W/D/L), không phải ước lượng số bàn
- **R² làm metric chính:** dễ loại nhầm model hợp lý khi MAE đã beat baseline

---

## 6. So sánh với nhánh W/D/L

| | **Total Goals** | **W/D/L** |
|--|-----------------|-----------|
| **Loại** | Hồi quy (đếm bàn) | Phân loại 3 lớp |
| **Output** | `total_goals_pred` (float) | Xác suất Thắng/Hòa/Thua |
| **Metric chính** | **MAE** (+ RMSE, R²) | **Multi-class log-loss** |
| **Baseline** | Đoán mean goals | Đoán tỷ lệ marginal |

Hai nhánh **không so sánh metric trực tiếp** — dùng đúng metric cho đúng bài toán.

---

## 7. FAQ

### Tại sao R² thấp (~0.05)?

Model chỉ giải thích ~5% biến động so với đoán trung bình. Trong bóng đá, điều này **không bất thường**:

- Nhiều yếu tố ngẫu nhiên: VAR, thẻ đỏ, penalty, chấn thương, tâm lý
- Target lệch phải, không phân phối chuẩn — R² kém nhạy với cải thiện nhỏ trên MAE
- **Tiêu chí thành công thực tế:** MAE beat baseline (1.362 < 1.406)

### Tại sao không dùng accuracy?

Thực tế 3 bàn, predict 2.4 → MAE = 0.6 (hữu ích). Làm tròn cả hai có thể tính "đúng" dù 2.4 và 3.4 khác nhau về chất lượng. Hồi quy cần metric đo **độ lớn sai số**, không chỉ đúng/sai.

### Tại sao train Poisson deviance nhưng báo cáo MAE?

**Deviance** là hàm loss phù hợp khi fit model Poisson trên dữ liệu đếm. **MAE** dễ đọc khi báo cáo kết quả. Hai vai trò khác nhau — tương tự classification train cross-entropy nhưng báo cáo F1.

### Model có "đoán đúng từng trận" không?

Không — MAE 1.36 nghĩa là sai trung bình ~1.4 bàn. Mục tiêu hiện tại là **beat baseline có ý nghĩa** và **chọn metric/model đúng bản chất**, không phải dự đoán chính xác tỷ số từng trận.

---

## 8. Tóm tắt nhanh

```text
Bài toán     → hồi quy đếm bàn (total_goals)
Metric chính → MAE (dễ hiểu, beat baseline)
Metric phụ   → RMSE (sai số lớn)
Chẩn đoán    → R² (thấp là expected)
Bắt buộc     → so baseline mean (MAE 1.406)
Kết quả      → Poisson MAE 1.362, RMSE 1.700, R² 0.050
```

**Nguồn số liệu:** `output/metrics.json`

**Tài liệu liên quan:**

- [poisson-vs-linear-regression.md](./poisson-vs-linear-regression.md) — tại sao chọn PoissonRegressor
- [README.md](./README.md) — mục lục
