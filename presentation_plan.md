# Kế hoạch thuyết trình — Dự đoán tổng số bàn thắng (Total Goals)

Script thuyết trình dễ hiểu — cập nhật từ [THA-569](/THA/issues/THA-569).

## Slide deck (11 slide + 4 slide bonus W/D/L)

## Phân công & Timeline (~15 phút + Q&A)

| Phút | Người | Slides | Nội dung |
|------|-------|--------|----------|
| 0:00 – 3:00 | **Anh Đức** | 1, 2, 3 | Giới thiệu · Bài toán & mục tiêu · Dữ liệu |
| 3:00 – 8:00 | **Hòa** | 4, 5, 6, 7 | EDA · Feature engineering · Chống leakage · Chọn model |
| 8:00 – 10:45 | **Hiệp** | 8, 9, 11 | Kết quả · Hậu xử lý & output · Hạn chế |
| 10:45 – 14:45 | **Hải** | B1–B4 | Bonus W/D/L *(Hải tự chuẩn bị)* |
| 14:45 – 15:00 | **Anh Đức** | 12 | Kết luận · Mở Q&A |

---

## Slide 1 — Tiêu đề

**Người nói:** Anh Đức · **Timing:** 0:00 – 0:30 (~30 giây)

### Trên slide

- Tên project: _Football Match Probability Prediction — Total Goals_
- Tên nhóm, môn học, ngày thuyết trình
- Context: Machine Learning · World Cup 2026
- Timeline 4 người nói

### Nói gì

> "Chào thầy/cô và các bạn. Hôm nay nhóm em trình bày dự án **Dự đoán tổng số bàn thắng trong bóng đá** bằng Machine Learning.
>
> Ý tưởng xuất phát từ một câu hỏi đơn giản: trước khi một trận bóng diễn ra, liệu chúng ta có thể **ước lượng trận đó sẽ có bao nhiêu bàn thắng**, dựa trên phong độ gần đây của hai đội?
>
> Dữ liệu của em là hơn **110 ngàn trận bóng đa giải** từ Kaggle, giai đoạn 2019–2021. Mục tiêu ứng dụng dài hạn của project là **phân tích và dự đoán World Cup 2026** — hôm nay em chỉ trình bày phương pháp và kết quả trên dữ liệu lịch sử, chưa trình bày kết quả dự đoán WC.
>
> Nhóm em có 4 người trình bày: em sẽ nói về bài toán và dữ liệu, sau đó **anh Hòa** trình bày phần kỹ thuật xử lý dữ liệu và chọn model, **anh Hiệp** trình bày kết quả và hạn chế, sau đó **Hải** trình bày phần bonus dự đoán xác suất thắng/hòa/thua, cuối cùng sẽ là phần kết luận."

### Chuyển slide

> "Trước khi đi vào kỹ thuật, em xin phép nói rõ vấn đề và mục tiêu của bài toán."

### Lưu ý

- Không dành quá 30 giây cho slide tiêu đề.
- Nếu có ảnh histogram phân phối bàn thắng — chỉ nhắc một câu: "Phân phối bàn thắng lệch phải, em sẽ quay lại ở phần EDA."

---

## Slide 2 — Vấn đề & Mục tiêu

**Người nói:** Anh Đức · **Timing:** 0:30 – 1:30 (~1 phút)

### Trên slide

| Thành phần | Chi tiết |
|-----------|---------|
| **Input** | Phong độ gần đây (10 trận gần nhất mỗi đội) + thông tin trận đấu |
| **Target** | `total_goals = home_goals + away_goals` (tách ra từ cột tỷ số) |
| **Output** | File `preds_test.csv` — cột `id` và `total_goals_pred` |
| **Metric** | MAE, RMSE, R² trên tập validation (20% cuối theo ngày) |

### Nói gì

> "Bài toán của nhóm em là: cho thông tin về một trận bóng sắp diễn ra — bao gồm giải đấu nào, trận cup hay giải thường, và **phong độ 10 trận gần nhất** của mỗi đội — hãy dự đoán trận đó sẽ có **tổng cộng bao nhiêu bàn thắng**.
>
> Ví dụ cụ thể: nếu trận kết quả 2-1, thì total goals = 2 + 1 = 3.
>
> **Tại sao bài toán này quan trọng?** Trong thực tế, việc ước lượng tổng bàn trước trận phục vụ nhiều mục đích: phân tích over/under trong cá cược thể thao, chọn đội hình fantasy, và đặc biệt — đây là **bài regression đơn giản hơn** để kiểm chứng pipeline trước khi mở rộng sang bài phân loại thắng/hòa/thua.
>
> **Mục tiêu cụ thể** gồm hai điều:
> - **Một:** Dự đoán phải chính xác hơn cách đoán bừa. Cách đoán bừa đơn giản nhất là luôn đoán mọi trận có khoảng 2.8 bàn — nếu model của em không thắng được mức này thì coi như vô nghĩa.
> - **Hai:** Pipeline phải **reproducible** — bất kỳ ai cũng có thể chạy lại notebook bằng Run All và thu được kết quả giống nhau."

### Chuyển slide

> "Để làm được điều đó, trước hết cần hiểu dữ liệu đầu vào."

### Lưu ý

- Không đi sâu implementation ở slide này — giữ ở mức bài toán.
- Không hứa "dự đoán chính xác từng trận."

---

## Slide 3 — Dữ liệu

**Người nói:** Anh Đức · **Timing:** 1:30 – 3:00 (~1.5 phút)

### Trên slide

- Nguồn: Kaggle, lịch sử trận đấu đa giải 2019–2021
- Tầm nhìn: dữ liệu 2019–2026 phục vụ WC 2026 (chỉ trình bày 2019–2021)
- Quy mô: 110,938 train / 72,711 test
- Cấu trúc: metadata trận + 10 trận lịch sử mỗi đội (~190 cột)
- Target: parse cột `score` → `total_goals`
- Ảnh preview: `dataset_preview.png`

| Giai đoạn | Phạm vi dữ liệu | Vai trò |
|-----------|-----------------|---------|
| 2019–2021 | Kaggle train/test (~110k / ~73k) | Huấn luyện & validate pipeline (trình bày hôm nay) |
| 2022–2025 | Lịch sử bổ sung | Cập nhật phong độ, chuẩn bị cho WC |
| 2026 | World Cup | **Mục tiêu dự đoán** — không trình bày output |

### Nói gì

> "Dữ liệu từ bộ dataset Kaggle, bao gồm lịch sử hơn **110 ngàn trận bóng đa giải** từ cuối 2019 đến giữa 2021.
>
> Về tầm nhìn dài hạn: nhóm em thu thập dữ liệu từ 2019 đến 2026 để phục vụ dự đoán World Cup 2026. Tuy nhiên, các số liệu em trình bày hôm nay chỉ dựa trên **giai đoạn 2019–2021** — đây là phần đã được huấn luyện và kiểm chứng đầy đủ.
>
> **Cấu trúc mỗi dòng dữ liệu** gồm khoảng 190 cột, chia làm 3 nhóm chính:
> - **Nhóm 1:** Thông tin trận hiện tại — giải đấu nào, ngày bao nhiêu, trận cup hay giải thường.
> - **Nhóm 2:** Lịch sử **10 trận gần nhất của đội nhà** — ghi bao nhiêu bàn, thủng bao nhiêu, đá sân nhà hay khách, nghỉ bao nhiêu ngày…
> - **Nhóm 3:** Lịch sử **10 trận gần nhất của đội khách** — cấu trúc giống hệt.
>
> **Target** — thứ em cần dự đoán — không có sẵn trong file chính. Em phải lấy cột tỷ số, ví dụ '2-1', tách ra rồi cộng lại: 2 + 1 = 3 bàn. Trung bình mỗi trận có khoảng **2.8 bàn**.
>
> Ngoài ra còn **72 ngàn trận test** không có đáp án — đây là phần em cần dự đoán và xuất kết quả."

### Chuyển slide

> "Nhìn nhanh phân phối target — đây là lý do em chọn model cho dữ liệu đếm, không phải regression thường. Xin mời anh Hòa."

---

## Slide 4 — EDA (Phân tích khám phá dữ liệu)

**Người nói:** Hòa · **Timing:** 3:00 – 4:30 (~1.5 phút)

### Trên slide

- Biểu đồ histogram phân phối total_goals (lệch phải, mode 2–3 bàn)
- % trận cup vs giải thường
- Missing rate cột rest days
- Date range: train 12/2019–05/2021; valid = 20% cuối (02–05/2021)
- Baseline mean ≈ 2.80 bàn

### Nói gì

> "Cảm ơn Anh Đức. Trước khi xây model, em thực hiện bước **EDA — Phân tích khám phá dữ liệu** — tức là nhìn tổng quan xem dữ liệu trông như thế nào, có vấn đề gì cần xử lý không.
>
> **Phát hiện thứ nhất — phân phối tổng bàn thắng:** Nhìn vào biểu đồ, ta thấy phân phối **lệch phải** — đa số trận có 2 đến 3 bàn, rất ít trận có trên 6 bàn. Dạng này cho thấy đây là **dữ liệu đếm** — số bàn luôn là số nguyên không âm, không phải dữ liệu liên tục kiểu chiều cao hay cân nặng. Điều này ảnh hưởng trực tiếp đến lựa chọn model mà em sẽ nói ở slide sau.
>
> **Phát hiện thứ hai — trận cup vs giải thường:** Dữ liệu có cả trận cup và trận giải thường. Trận cup thường có pattern bàn thắng khác, nên em giữ cờ `is_cup` làm một feature.
>
> **Phát hiện thứ ba — dữ liệu bị thiếu:** Khoảng 1% dữ liệu bị thiếu cột ngày nghỉ giữa các trận. Em xử lý bằng cách lấp bằng trung vị, nhưng chỉ tính trung vị **trên tập train** thôi — lý do em sẽ giải thích ở slide chống leakage.
>
> **Về cách chia dữ liệu:** Em lấy **20% trận mới nhất** theo ngày làm tập validation — tức khoảng từ tháng 2 đến tháng 5/2021. Mốc so sánh: trung bình total goals trên tập train khoảng **2.80 bàn**."

### Chuyển slide

> "Từ dữ liệu thô gần 190 cột, em tạo ra 18 features có chủ đích."

---

## Slide 5 — Feature Engineering (Tạo đặc trưng)

**Người nói:** Hòa · **Timing:** 4:30 – 6:00 (~1.5 phút)

### Trên slide

- Sơ đồ: _10 trận lịch sử → tổng hợp → **18 features**_
- 4 nhóm feature (bảng có cột Ý nghĩa và Lý do)
- Quyết định thiết kế: bỏ win_rate, draw_rate, points_per_game

| Nhóm | Features | Ý nghĩa | Lý do chọn |
|------|----------|---------|------------|
| Side stats (×2 đội) | avg goals for/against, goal diff, home rate, cup rate, rest days | Phong độ ghi bàn, phòng thủ, sân nhà, lịch nghỉ | Phản ánh sức tấn công & phòng ngự gần đây |
| Aggregate | sum_avg_goals_for, sum_avg_goals_against | Tổng sức tấn công/phòng thủ hai đội | Khi cả hai mạnh tấn công → nhiều bàn |
| League | league_goal_rate (mean-encoding, chỉ trên train) | Nhịp bàn trung bình theo giải | Mỗi giải có đặc thù riêng |
| Flags | is_cup, missing rest days | Trận cup; cờ thiếu dữ liệu | Cup khác league; xử lý missing |

*(Slide backup: bảng đầy đủ 18 features nếu bị hỏi sâu — xem phụ lục cuối file)*

### Nói gì

> "Dữ liệu thô có gần 190 cột nhưng đa phần là lịch sử 10 trận dạng rời rạc — model không hiểu được trực tiếp. Em phải **tổng hợp** chúng thành 18 con số có ý nghĩa. Quá trình này gọi là **feature engineering**.
>
> Em chia 18 features thành **4 nhóm:**
>
> **Nhóm 1 — Phong độ mỗi đội**, 12 features: Từ 10 trận gần nhất, em tính trung bình bàn ghi được, bàn thủng lưới, hiệu số bàn thắng, tỷ lệ đá sân nhà, tỷ lệ trận cup, và số ngày nghỉ — tính riêng cho đội nhà và đội khách.
>
> **Nhóm 2 — Tổng hợp hai đội**, 2 features: Cộng trung bình bàn ghi của hai đội lại, và cộng trung bình bàn thủng. Ý tưởng là: nếu cả hai đội đều ghi nhiều bàn và thủng lưới nhiều → trận này có khả năng nhiều bàn.
>
> **Nhóm 3 — Giải đấu**, 1 feature: Trung bình tổng bàn theo từng giải, vì mỗi giải có nhịp bàn riêng — ví dụ Bundesliga thường nhiều bàn hơn Serie A.
>
> **Nhóm 4 — Cờ đánh dấu**, 3 features: Trận cup hay league, và cờ báo có bị thiếu dữ liệu ngày nghỉ không.
>
> **Quyết định thiết kế quan trọng:** Em cố ý **loại bỏ** win_rate, draw_rate, và points_per_game. Lý do: chúng phản ánh **kết quả trận** — ai thắng ai thua — chứ không phản ánh **số bàn**. Một đội thắng 1-0 và thắng 5-0 đều được 3 điểm, nhưng tổng bàn hoàn toàn khác nhau."

### Chuyển slide

> "Feature xong rồi — vấn đề tiếp theo là làm sao huấn luyện và kiểm tra mà không bị rò rỉ dữ liệu."

---

## Slide 6 — Tránh rò rỉ dữ liệu (Leakage)

**Người nói:** Hòa · **Timing:** 6:00 – 7:00 (~1 phút)

### Trên slide

- Time-based split: 80% cũ → train (88,751 trận), 20% mới → valid (22,187 trận)
- `league_goal_rate`: mean-encoding **chỉ trên train fold**
- `rest_days` impute median **chỉ trên train fold** (home ≈ 6.93, away ≈ 6.94 ngày)
- Không dùng cột `score` làm feature

### Nói gì

> "Rò rỉ dữ liệu — hay gọi là **data leakage** — là khi model vô tình 'nhìn trộm' thông tin mà lẽ ra nó không được biết. Đây là lỗi nghiêm trọng nhất trong ML vì model trông rất giỏi nhưng thực tế rất tệ.
>
> Em áp dụng **3 biện pháp chống leakage:**
>
> **Thứ nhất — chia dữ liệu theo thời gian, không chia ngẫu nhiên.** 80% trận cũ nhất để huấn luyện — khoảng 88 ngàn trận, 20% trận mới nhất để kiểm tra — khoảng 22 ngàn trận. Tại sao? Vì trong thực tế ta luôn dùng quá khứ đoán tương lai, không ai nhìn tương lai đoán quá khứ.
>
> **Thứ hai — khi tính trung bình bàn thắng theo giải đấu**, em chỉ dùng dữ liệu train. Nếu dùng cả validation thì con số trung bình đã chứa 'một phần đáp án' → leakage. Giải mới chưa gặp trong train → dùng trung bình toàn cục thay thế.
>
> **Thứ ba — khi lấp dữ liệu bị thiếu ngày nghỉ**, cũng chỉ tính trung vị trên train: khoảng 6.93 ngày cho đội nhà, 6.94 ngày cho đội khách. Và tất nhiên, cột tỷ số — chính là đáp án — **tuyệt đối không dùng** làm feature.
>
> Thông điệp em muốn nhấn mạnh: nhóm em không chỉ fit model, mà **thiết kế validation đúng cách** — thể hiện hiểu biết về ML trong thực tế."

### Chuyển slide

> "Với setup chống leakage này, em so sánh baseline và model chính."

---

## Slide 7 — Lựa chọn Model

**Người nói:** Hòa · **Timing:** 7:00 – 8:00 (~1 phút)

### Trên slide

- **Baseline:** Luôn dự đoán trung bình (≈ 2.80 bàn) → MAE = 1.406
- **Model chính:** `StandardScaler` → `PoissonRegressor`
- Tại sao Poisson, không Linear Regression

### Nói gì

> "**Baseline** — mốc so sánh đơn giản nhất: luôn đoán mọi trận có 2.8 bàn — là trung bình tập train. Cách này cho MAE = 1.406 trên tập validation, nghĩa là trung bình sai khoảng 1.4 bàn/trận. Model của em phải tốt hơn mức này mới có giá trị.
>
> **Model chính:** PoissonRegressor kết hợp StandardScaler.
>
> **Tại sao chọn Poisson chứ không phải Linear Regression thường?** Ba lý do:
>
> - **Một:** Tổng bàn thắng là **dữ liệu đếm** — 0, 1, 2, 3… — luôn không âm. Linear Regression có thể cho ra giá trị âm, ví dụ 'trận này âm 0.3 bàn' — vô nghĩa.
> - **Hai:** PoissonRegressor tính toán trên thang logarithm rồi chuyển ngược bằng hàm mũ — nên output **luôn dương**, không bao giờ dự đoán bàn thắng âm.
> - **Ba:** Linear Regression giả định target là dữ liệu liên tục, phân phối đối xứng — không khớp với dữ liệu đếm lệch phải.
>
> StandardScaler đưa tất cả features về cùng thang đo trước khi đưa vào model, giúp model hội tụ nhanh hơn — chỉ chuẩn hóa features, không chuẩn hóa target."

### Chuyển slide

> "Kết quả trên tập validation — số lấy trực tiếp từ file metrics.json. Xin mời Hiệp."

---

## Slide 8 — Kết quả

**Người nói:** Hiệp · **Timing:** 8:00 – 9:30 (~1.5 phút)

### Trên slide

|      | Baseline | Poisson |
|------|----------|---------|
| MAE  | 1.406    | **1.362** |
| RMSE | 1.755    | **1.700** |
| R²   | —        | 0.050   |

- Valid set: 22,187 trận · Train fold: 88,751 trận

### Nói gì

> "Cảm ơn Hòa. Đây là kết quả trên tập validation gồm hơn 22 ngàn trận — tất cả số liệu lấy trực tiếp từ file `metrics.json`, em không làm tròn.
>
> **MAE — sai số trung bình:** Baseline sai 1.406 bàn mỗi trận, model Poisson sai **1.362 bàn**. Cải thiện khoảng **3%** so baseline. Nói cách khác, trung bình model dự đoán lệch khoảng 1.4 bàn so với thực tế — với mean 2.8 bàn, đây là cải thiện có ý nghĩa, dù chưa phải 'đoán đúng từng trận'.
>
> **RMSE** — thước đo phạt nặng những lần sai nhiều — cũng tốt hơn baseline: 1.700 so với 1.755. Nghĩa là model không chỉ sai ít hơn trung bình, mà còn không có trường hợp sai quá tệ.
>
> **R² = 0.050** — model giải thích được khoảng 5% sự biến thiên. Nghe thấp, nhưng em xin nói thẳng: **bóng đá vốn rất khó đoán**. Quá nhiều yếu tố ngẫu nhiên không có trong dữ liệu — VAR, thẻ đỏ, penalty, chấn thương, tâm lý. Ngay cả nhà cái chuyên nghiệp cũng không đoán chính xác tổng bàn từng trận. Điều quan trọng là **MAE thấp hơn baseline** — model đã học được tín hiệu hữu ích từ dữ liệu. Signal có, nhưng yếu — em nói thẳng, không che."

### Chuyển slide

> "Sau khi chọn model, em xử lý thêm trước khi xuất kết quả."

---

## Slide 9 — Hậu xử lý & Output

**Người nói:** Hiệp · **Timing:** 9:30 – 10:15 (~45 giây)

### Trên slide

- Clip prediction: `[0, p99 ≈ 8 bàn]`
- Full refit trên toàn bộ 110,938 trận trước khi predict test
- Output: `metrics.json` + `preds_test.csv` (~72k trận)
- Reproducible: notebook Run All, self-contained
- (Optional) Demo: 3–5 dòng preds_test.csv

### Nói gì

> "Sau khi có model, em thực hiện hai bước hậu xử lý:
>
> **Bước một — clip dự đoán** trong khoảng 0 đến 8 bàn. Tại sao 8? Vì 99% trận trong tập train có không quá 8 bàn. Clip để tránh trường hợp model dự đoán quá cao cho những trận hiếm gặp kiểu 7-0 hay 8-1 — vài dự đoán cực đoan có thể kéo cả chất lượng model xuống.
>
> **Bước hai — huấn luyện lại model trên toàn bộ dữ liệu.** Khi validation xong, em đã hài lòng với model — giờ em tận dụng luôn 20% validation set, gộp chung với tập train, huấn luyện lại trên toàn bộ **110 ngàn trận** để model có được nhiều thông tin nhất trước khi dự đoán test.
>
> **Output:** Hai file — `metrics.json` chứa toàn bộ thông số và metrics pipeline, và `preds_test.csv` chứa dự đoán cho hơn 72 ngàn trận test. Notebook là **self-contained** — chạy Run All là xong, không phụ thuộc file bên ngoài."

### Chuyển slide

> "Trước khi sang phần bonus, em thừa nhận thẳng thắn các hạn chế và hướng cải thiện."

---

## Slide 11 — Hạn chế & Hướng cải thiện

**Người nói:** Hiệp · **Timing:** 10:15 – 10:45 (~30 giây)

### Trên slide

| Hạn chế | Hướng cải thiện |
|---------|----------------|
| R² thấp (~0.05) | Thêm feature: xG, lineup, weather; model phức tạp hơn |
| Chỉ 18 features | Feature selection bằng SHAP để hiểu contribution |
| Poisson đơn giản | Negative Binomial, gradient boosting |
| Chưa ensemble | Kết hợp LightGBM tabular (như nhánh W/D/L) |

### Nói gì

> "Em xin thẳng thắn về hạn chế:
>
> **R² thấp** — model chưa giải thích được phần lớn sự biến thiên. Hướng cải thiện: bổ sung thêm thông tin mà hiện chưa có trong dữ liệu — expected goals, đội hình thi đấu, thời tiết — hoặc thử model phức tạp hơn.
>
> **Chỉ 18 features** — chưa khai thác hết, có thể dùng SHAP để phân tích feature nào thực sự hữu ích.
>
> **Poisson là model tuyến tính đơn giản** — không bắt được tương tác phức tạp. Có thể thử Negative Binomial hoặc gradient boosting.
>
> **Chưa ensemble** — chỉ dùng 1 model. Nhánh W/D/L mà Hải sẽ trình bày đã chứng minh ensemble cho kết quả tốt hơn.
>
> Tuy nhiên, model vẫn **hoàn thành mục tiêu**: beat baseline, pipeline reproducible, và đặt nền tảng kỹ thuật vững chắc cho bài toán phức tạp hơn."

### Chuyển slide

> "Em xin phép nhường phần tiếp theo cho Hải — trình bày phần bonus dự đoán xác suất thắng/hòa/thua."

---

## Slides B1–B4 — Bonus: Dự đoán xác suất W/D/L

**Người nói:** Hải · **Timing:** 10:45 – 14:45 (~4 phút)

> **Phần này Hải tự chuẩn bị.** Dưới đây chỉ ghi khung nội dung để các thành viên khác nắm flow tổng thể và biết Hải sẽ nói gì.

---

### Slide B1 — Bối cảnh: Từ tổng bàn → xác suất W/D/L (~45 giây)

**Nội dung chính:**

- Đây là phần **bonus** — thuật toán nâng cao, không nằm trong chương trình cơ bản
- Bài toán: Phân loại 3 lớp — home / draw / away
- Đầu ra: Ma trận xác suất `[p_home, p_draw, p_away]` (tổng = 1)
- Metric chính: **Log-Loss** (không chỉ Accuracy)
- Liên kết với Total Goals: Total Goals cho biết _có bao nhiêu bàn_; W/D/L cho biết _ai thắng_

---

### Slide B2 — Feature engineering W/D/L (~1 phút)

**Nội dung chính:**

- Nguồn: cùng lịch sử 10 trận, nhưng aggregate theo **3 / 5 / 10** trận (rolling windows)
- 4 nhóm feature: Phong độ · Rating · Bối cảnh & ổn định HLV · Đối chiếu trực tiếp hai đội
- Feature phong phú hơn Total Goals: points_avg, win_rate, rating_diff, same_coach_rate, venue_form_diff
- Anti-leakage: loại `score` và `target` khỏi feature

---

### Slide B3 — Model: LightGBM + CatBoost & validation (~1 phút)

**Nội dung chính:**

- Baseline: Uniform 1/3 và train-prior (tần suất nhãn train)
- Hai model: LightGBM + CatBoost (multiclass, metric multi_logloss)
- Validation: Stratified 5-Fold OOF + time-based holdout
- Ensemble: blend hai model với trọng số tối ưu trên OOF
- Hậu xử lý: clip + normalize xác suất (tổng = 1)

---

### Slide B4 — Kết quả W/D/L & takeaway (~1 phút)

**Nội dung chính:**

| Model | OOF Log-Loss |
|-------|-------------|
| Uniform 1/3 | 1.099 |
| Train prior | 1.073 |
| LightGBM | 1.023 |
| CatBoost | 1.005 |
| **Ensemble** | **1.005** |

- Accuracy OOF: ~48.9% — Balanced Accuracy: ~42.1%
- Thách thức: lớp `draw` recall chỉ ~5.7% — model thiên về `home`
- Takeaway: Log-Loss tốt ≠ dự đoán nhãn `draw` tốt; submission vẫn là xác suất

---

**Sau slide B4, Hải chuyển lại cho Anh Đức:**

> "Tóm lại phần bonus và quay lại kết luận chung."

---

## Slide 12 — Kết luận & Q&A

**Người nói:** Anh Đức · **Timing:** 14:45 – 15:00 (~15 giây) + Q&A 5–8 phút

### Trên slide

- 4 điểm kết luận
- Liên kết ecosystem: Total Goals → W/D/L probability
- Mở Q&A

### Nói gì

> "Tóm lại, nhóm em rút ra **4 điểm chính:**
>
> **Một — Bài toán rõ ràng:** Dự đoán tổng bàn mỗi trận từ phong độ gần đây và thông tin trận đấu, đo bằng MAE, RMSE, R².
>
> **Hai — Pipeline reproducible:** Chia dữ liệu theo thời gian, chống leakage ở mọi bước, notebook chạy Run All là xong.
>
> **Ba — Poisson thắng baseline:** MAE 1.362 so với 1.406 — signal yếu nhưng có thật, phù hợp bản chất bóng đá. Đây là nền tảng kỹ thuật cho bài W/D/L probability sau này.
>
> **Bốn — Bonus W/D/L:** Ensemble LightGBM + CatBoost đạt Log-Loss 1.005 trên OOF — phù hợp mục tiêu nộp xác suất, không chỉ nhãn cứng.
>
> Em xin mở phần hỏi đáp. Cảm ơn thầy/cô và các bạn đã lắng nghe."

---

## Hướng dẫn trình bày

### Nên chia sẻ

- Định nghĩa bài toán và metric đánh giá
- Lý do chọn Poisson (count data) — không chỉ nói "em chọn" mà giải thích **tại sao**
- Time-based validation và các biện pháp chống leakage
- Số liệu thật từ `metrics.json` — **không làm tròn sai** (MAE 1.362, RMSE 1.700, R² 0.050)
- Quyết định loại bỏ feature (win_rate, points…) và lý do
- Hạn chế thẳng thắn + roadmap cải thiện
- (Optional) Demo notebook chạy end-to-end — mention ngắn ở slide 9

### Không nên (hoặc chỉ mention ngắn)

- Chi tiết 180+ cột raw history — quá kỹ thuật, gây mất tập trung
- Toàn bộ code feature engineering trên slide
- So sánh với SOTA betting models (không có benchmark)
- Hứa "model dự đoán chính xác từng trận" — dữ liệu không support
- Claim notebook W/D/L đã chạy live nếu chưa sync code — dùng số "theo plan"

### Chuẩn bị Q&A

Đọc kỹ `prepare_questions.md`. Ít nhất chuẩn bị 3 câu "khó" phần Total Goals (Q2, Q5, Q6) + 2 câu bonus W/D/L (Q13, Q14):

| Câu hỏi | Trả lời ngắn |
|---------|-------------|
| R² = 0.05 — model tệ sao? | Bóng đá nhiều yếu tố ngẫu nhiên. MAE < baseline = đã học được tín hiệu. |
| `league_goal_rate` có bị leakage? | Không — tính chỉ trên train fold. League lạ → fallback global mean. |
| MAE 1.36 thực tế nghĩa gì? | Sai trung bình ~1.4 bàn/trận. Cho expected value, không phải cam kết. |
| Sao bỏ win_rate? | Phản ánh kết quả (thắng/thua), không phản ánh số bàn. 1-0 và 5-0 cùng win_rate. |
| Cải thiện thế nào? | Rolling windows 3/5/10, LightGBM regression, ensemble, thêm xG/weather. |
| Tại sao Log-Loss chứ không Accuracy? (W/D/L) | Competition yêu cầu xác suất. Log-Loss đánh giá chất lượng phân phối xác suất. |
| Draw recall 5.7% — model hỏng? (W/D/L) | Không hỏng cho mục tiêu nộp xác suất. Draw hiếm, khó phân biệt. |

---

## Checklist trước ngày thuyết trình

- [ ] Chạy **Run All** notebook, chụp screenshot output metrics
- [ ] Chuẩn bị histogram `total_goals` từ EDA cell (slide 3–4)
- [ ] (Optional) Scatter predicted vs actual trên valid set (slide 8)
- [ ] Copy số từ `metrics.json` — **không làm tròn sai**
- [ ] Rehearse Q&A — đọc Q1–Q15 trong `prepare_questions.md`
- [ ] Chuẩn bị 1 slide backup: danh sách 18 features đầy đủ (slide 5)
- [ ] Rehearse phần bonus B1–B4 (~4 phút) — phối hợp với Hải
- [ ] Kiểm tra thời lượng tổng ≤ **15 phút** trình bày + Q&A
- [ ] Đối chiếu speaker notes với slide deck thực tế (`presentation_assets/slides.md`)

---

## Phụ lục — Slide backup: 18 features đầy đủ

| #   | Feature                    | Nhóm            | Ý nghĩa |
| --- | -------------------------- | --------------- | ------- |
| 1   | `is_cup`                   | Flags           | Trận cup (1) hay league (0) |
| 2   | `home_missing_rest_days`   | Flags           | Thiếu dữ liệu ngày nghỉ đội nhà |
| 3   | `away_missing_rest_days`   | Flags           | Thiếu dữ liệu ngày nghỉ đội khách |
| 4   | `home_avg_goals_for`       | Side stats      | TB bàn ghi được (10 trận) — đội nhà |
| 5   | `away_avg_goals_for`       | Side stats      | TB bàn ghi được — đội khách |
| 6   | `home_avg_goals_against`   | Side stats      | TB bàn thủng lưới — đội nhà |
| 7   | `away_avg_goals_against`   | Side stats      | TB bàn thủng lưới — đội khách |
| 8   | `home_avg_goal_diff`       | Side stats      | TB hiệu số bàn — đội nhà |
| 9   | `away_avg_goal_diff`       | Side stats      | TB hiệu số bàn — đội khách |
| 10  | `home_hist_play_home_rate` | Side stats      | Tỷ lệ đá sân nhà trong 10 trận |
| 11  | `away_hist_play_home_rate` | Side stats      | Tỷ lệ đá sân nhà — đội khách |
| 12  | `home_hist_cup_rate`       | Side stats      | Tỷ lệ trận cup trong lịch sử |
| 13  | `away_hist_cup_rate`       | Side stats      | Tỷ lệ trận cup — đội khách |
| 14  | `home_days_since_last`     | Side stats      | Số ngày từ trận trước — đội nhà |
| 15  | `away_days_since_last`     | Side stats      | Số ngày từ trận trước — đội khách |
| 16  | `sum_avg_goals_for`        | Aggregate       | Tổng TB bàn ghi hai đội |
| 17  | `sum_avg_goals_against`    | Aggregate       | Tổng TB bàn thủng lưới hai đội |
| 18  | `league_goal_rate`         | League encoding | TB total goals theo giải (train-only) |

---

## Tài liệu tham chiếu trong repo

```
presentation_plan.md                      ← file này (script + speaker notes)
prepare_questions.md                      ← Q&A Q1–Q15
total_goals_linear_regression_plan.md     ← implementation plan
total_goals_linear_regression_solution.ipynb
output/metrics.json
output/preds_test.csv
presentation_assets/slides.md             ← slide deck Marp
presentation_assets/dataset_preview.png   ← preview dataset
probability_time_series_plan.md           ← số liệu OOF W/D/L (Log-Loss, recall)
football_match_probability_implementation_plan.md  ← nhánh W/D/L (implementation)
```
