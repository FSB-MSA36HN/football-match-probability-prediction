# Báo Cáo Phân Tích Mã Nguồn và Giải Pháp Mô Hình Dự Đoán Kết Quả Trận Đấu Bóng Đá

Báo cáo này phân tích chi tiết mã nguồn hiện tại trong tập tin [football_match_probability_solution.ipynb](file:///Users/thanhhigk/Study/machine_learning_final/football_match_probability_solution.ipynb) nhằm giải quyết bài toán dự đoán kết quả trận đấu bóng đá (Home / Draw / Away). Mã nguồn hiện tại vẫn tối ưu đầu ra xác suất vì đây là định dạng submission và là cách đánh giá ổn định nhất bằng Log-Loss, đồng thời đã bổ sung tầng diễn giải để chuyển xác suất thành nhãn kết quả cụ thể (`predicted_result`) và so sánh với nhãn thật (`target`) trên tập train bằng Out-of-Fold prediction. Nội dung được trình bày cụ thể, dễ hiểu theo các chuẩn mực và ngôn ngữ chuyên ngành Khoa học dữ liệu & Học máy (Machine Learning).

---

## 1. Mô Tả Tập Dữ Liệu (Dataset Description)

Dữ liệu của bài toán bao gồm hai tập tin chính chứa các thông tin tĩnh của trận đấu hiện tại kết hợp với chuỗi thời gian lịch sử của hai đội bóng:

*   **Tập huấn luyện (Training Set - `train.csv`):**
    *   **Kích thước:** 144,290 dòng (rows) × 191 cột (columns).
    *   **Mục tiêu huấn luyện:** Cột nhãn `target` (gồm 3 lớp: `home`, `draw`, `away`) và cột tỷ số thực tế `score`.
    *   **Lưu ý quan trọng:** Cột `score` chỉ xuất hiện trong tập huấn luyện và biểu thị kết quả tỷ số thực tế của trận đấu hiện tại. Cột này **bị loại bỏ hoàn toàn** khỏi tập thuộc tính huấn luyện để tránh hiện tượng rò rỉ thông tin dữ liệu (Data Leakage).
*   **Tập kiểm tra (Test Set - `test.csv`):**
    *   **Kích thước:** 72,711 dòng × 189 cột.
    *   **Đặc điểm:** Không chứa cột nhãn `target` và cột tỷ số thực tế `score`.
*   **Tập ví dụ kết quả đầu ra (Submission Template - `output_example.csv`):**
    *   **Kích thước:** 72,711 dòng × 4 cột (`id`, `home`, `draw`, `away`).
    *   **Mục đích:** Định dạng cấu trúc và thứ tự dòng cần tuân thủ khi nộp kết quả dự đoán.

### Cấu trúc thông tin trong tập dữ liệu:
1.  **Các thuộc tính tĩnh (Static Match Features):** Là thông tin của trận đấu hiện tại, bao gồm:
    *   `league_id` (Mã giải đấu), `is_cup` (Giải đấu có phải là cúp loại trực tiếp hay không).
    *   `home_team_coach_id` (Mã huấn luyện viên đội nhà), `away_team_coach_id` (Mã huấn luyện viên đội khách).
    *   `match_date` (Thời gian diễn ra trận đấu).
2.  **Chuỗi thời gian lịch sử (Historical Sequence Features):** Chuỗi thời gian gồm 10 trận gần nhất của cả hai đội (đội nhà và đội khách), được ký hiệu bằng chỉ số từ $i = 1$ (trận gần nhất) đến $10$ (trận xa nhất). Các thuộc tính lịch sử bao gồm:
    *   `goal`: Số bàn thắng ghi được trong trận lịch sử $i$.
    *   `opponent_goal`: Số bàn thua (số bàn thắng của đối thủ) trong trận lịch sử $i$.
    *   `rating` và `opponent_rating`: Điểm đánh giá sức mạnh của đội bóng và đối thủ tại trận đấu $i$.
    *   `is_play_home`: Cờ biểu thị trận đấu lịch sử đó đội bóng đá trên sân nhà (1) hay sân khách (0).
    *   `is_cup`: Trận lịch sử $i$ có thuộc giải đấu cúp hay không.
    *   `coach`: Mã huấn luyện viên dẫn dắt trong trận lịch sử $i$.
    *   `league_id`: Mã giải đấu của trận lịch sử $i$.
    *   `match_date`: Ngày diễn ra trận lịch sử $i$.

---

## 2. Định Nghĩa Bài Toán (Problem Definition)

### 2.1. Dạng Bài Toán
Đây là bài toán **Phân loại đa lớp (Multi-class Classification)** với 3 nhãn đầu ra tương ứng với kết quả của trận đấu bóng đá:
*   `home` (Lớp 0): Đội nhà giành chiến thắng.
*   `draw` (Lớp 1): Hai đội hòa nhau.
*   `away` (Lớp 2): Đội khách giành chiến thắng.

### 2.2. Đầu Vào và Đầu Ra (Input & Output)
*   **Đầu vào (Input):** Vectơ thuộc tính của trận đấu hiện tại ghép nối với chuỗi đặc trưng được tính toán từ lịch sử 10 trận gần nhất của cả hai đội bóng (đã được xử lý khuyết và chuẩn hóa).
*   **Đầu ra xác suất (Probability Output):** Một ma trận xác suất dự đoán $P$ có kích thước $[N, 3]$, với $N$ là số trận đấu cần dự đoán. Mỗi dòng $i$ trong ma trận là vectơ xác suất đại diện cho ba kết quả:
    $$\hat{\mathbf{y}}_i = [p_{i,\text{home}}, p_{i,\text{draw}}, p_{i,\text{away}}]$$
    Đầu ra này được lưu vào `dataset/submission.csv` theo đúng format `id,home,draw,away`.
*   **Đầu ra nhãn kết quả (Hard-label Output):** Sau khi có xác suất, mã nguồn lấy lớp có xác suất cao nhất để tạo nhãn kết quả cụ thể:
    $$\text{predicted\_result}_i = \arg\max_{c \in \{\text{home}, \text{draw}, \text{away}\}} p_{i,c}$$
    Nhãn này nhận một trong ba giá trị: `home`, `draw`, hoặc `away`.
*   **Đầu ra đánh giá trên train:** Với tập train, mã nguồn tạo bảng `dataset/train_result_evaluation.csv` gồm các cột `id`, `actual_result`, `predicted_result`, `is_correct`, `confidence`, `home`, `draw`, `away`. Trong đó `actual_result` lấy từ `target`, `predicted_result` lấy từ xác suất OOF cao nhất, và `is_correct` cho biết dự đoán đúng hay sai.
*   **Đầu ra dự đoán nhãn trên test:** Với tập test, mã nguồn tạo bảng `dataset/test_result_predictions.csv` gồm `id`, `predicted_result`, `confidence`, `home`, `draw`, `away`. Do `test.csv` không có `target` nên file này chỉ dùng để xem dự đoán, không dùng để tính accuracy.

### 2.3. Điều Kiện Ràng Buộc (Constraints)
Xác suất dự đoán cho mỗi trận đấu phải tuân thủ nghiêm ngặt các tiên đề xác suất:
1.  Các giá trị xác suất nằm trong đoạn $[0, 1]$:
    $$0.0 \le p_{i,c} \le 1.0 \quad \forall c \in \{\text{home}, \text{draw}, \text{away}\}$$
2.  Tổng xác suất của 3 kết quả trên mỗi dòng phải bằng đúng $1.0$:
    $$p_{i,\text{home}} + p_{i,\text{draw}} + p_{i,\text{away}} = 1.0$$

### 2.4. Hàm Mục Tiêu Tối Ưu (Optimization Metric)
Hàm đánh giá hiệu năng được tối ưu hóa trực tiếp là **Multi-class Log-Loss** (Entropy chéo đa lớp). Đây vẫn là metric chính vì bài toán gốc yêu cầu dự đoán xác suất, không chỉ dự đoán nhãn thắng/hòa/thua. Công thức toán học như sau:
$$\text{Log-Loss} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=0}^{2} y_{i,c} \log(p_{i,c})$$

Trong đó:
*   $N$ là tổng số mẫu (trận đấu) được đánh giá.
*   $y_{i,c}$ là biến chỉ thị nhị phân (One-hot encoded target), nhận giá trị $1$ nếu kết quả thực tế của trận đấu $i$ là lớp $c$, ngược lại nhận giá trị $0$.
*   $p_{i,c}$ là xác suất mô hình dự đoán trận đấu $i$ có kết quả là lớp $c$.
*   **Mục tiêu:** Cực tiểu hóa giá trị Log-Loss. Giá trị Log-Loss càng nhỏ thể hiện phân phối xác suất dự đoán của mô hình càng tiệm cận với phân phối thực tế của nhãn trận đấu.

Ngoài Log-Loss, mã nguồn mới bổ sung các metric đánh giá nhãn kết quả cụ thể:
*   **Accuracy:** Tỷ lệ dòng có `predicted_result == actual_result`.
*   **Balanced Accuracy:** Trung bình accuracy/recall theo từng lớp `home`, `draw`, `away`, giúp tránh việc mô hình nhìn có vẻ tốt chỉ vì dự đoán nhiều vào lớp phổ biến.
*   **Per-class Recall / Class Accuracy:** Tỷ lệ dự đoán đúng riêng cho từng lớp thật.
*   **Confusion Matrix:** Bảng đối chiếu `actual_result x predicted_result` để xem mô hình đang nhầm lớp nào sang lớp nào.

---

## 3. Quy Trình Tiền Xử Lý Dữ Liệu và Kỹ Nghệ Đặc Trưng (Data Preprocessing & Feature Engineering)

Quy trình tiền xử lý và kỹ nghệ đặc trưng trong mã nguồn được tổ chức một cách hệ thống qua hàm `build_tabular_features` và các hàm phụ trợ nhằm biến đổi chuỗi thời gian lịch sử sang dạng bảng dữ liệu tĩnh có tính biểu diễn cao.

### 3.1. Tiền Xử Lý Dữ Liệu Thô (Raw Data Preprocessing)
*   **Chuẩn hóa thời gian:** Chuyển đổi định dạng cột `match_date` từ dạng chuỗi văn bản sang kiểu dữ liệu thời gian `datetime64` một cách an toàn thông qua hàm `safe_to_datetime`.
*   **Chuẩn hóa biến Logic (Boolean):** Sử dụng hàm `safe_bool_to_float` để ánh xạ tất cả các biến logic hoặc các chuỗi dạng `'True'`, `'False'`, `'1'`, `'0'` về giá trị số thực `1.0` (đúng) và `0.0` (sai).
*   **Sắp xếp thời gian:** Sắp xếp tập dữ liệu huấn luyện theo trình tự tăng dần của mốc thời gian diễn ra trận đấu (`match_date_dt`) để phục vụ cho việc phân chia tập validation theo thời gian một cách chuẩn xác.

### 3.2. Kỹ Nghệ Đặc Trưng (Feature Engineering)

Mã nguồn sinh ra các nhóm đặc trưng chính sau đây:

#### A. Đặc trưng thời gian hiện tại (Temporal Features)
Từ thuộc tính `match_date_dt` diễn ra trận đấu hiện tại, trích xuất:
*   Năm (`match_year`), Tháng (`match_month`), Ngày (`match_day`), Thứ tự ngày trong tuần (`match_dayofweek`), Tuần trong năm (`match_weekofyear`), và cờ cuối tuần (`match_is_weekend`).
*   **Mã hóa tuần hoàn (Cyclic Encoding):** Áp dụng phép biến đổi lượng giác (Sine và Cosine) cho tháng (`month_sin`, `month_cos`) và thứ tự ngày trong tuần (`dow_sin`, `dow_cos`) để mô phỏng tính chu kỳ tự nhiên của thời gian (ví dụ: tháng 12 và tháng 1 liền kề nhau về mặt chu kỳ).

#### B. Phân tích chuỗi lịch sử đội bóng (Historical Sequence Features)
Với mỗi đội (`home` và `away`), mã nguồn duyệt qua chuỗi 10 trận đấu lịch sử để xây dựng các đặc trưng thống kê tổng hợp theo các cửa sổ thời gian (window) ngắn hạn, trung hạn và dài hạn (**3, 5, và 10 trận gần nhất**):

1.  **Chỉ số kết quả trận đấu (Match Outcome Metrics):**
    *   Tính toán hiệu số bàn thắng bại của mỗi trận lịch sử: $\text{goal\_diff} = \text{goal} - \text{opponent\_goal}$.
    *   Xác định kết quả trận đấu lịch sử: Thắng (Win = 1 nếu hiệu số $>0$), Hòa (Draw = 1 nếu hiệu số $=0$), Thua (Loss = 1 nếu hiệu số $<0$).
    *   Tính điểm phong độ (Points): 3 điểm cho trận thắng, 1 điểm cho trận hòa, 0 điểm cho trận thua.
    *   **Thống kê tổng hợp (Aggregations):** Tính toán tổng số điểm phong độ, trung bình điểm phong độ, tỷ lệ thắng/hòa/thua, trung bình số bàn thắng ghi được, trung bình số bàn thua và độ lệch chuẩn của bàn thắng/thua trong các cửa sổ 3, 5, 10 trận gần nhất.
2.  **Chỉ số sức mạnh (Rating Strength Metrics):**
    *   Tính chênh lệch điểm đánh giá sức mạnh giữa đội bóng và đối thủ lịch sử: $\text{rating\_diff} = \text{rating} - \text{opponent\_rating}$.
    *   **Thống kê tổng hợp:** Tính giá trị trung bình điểm rating của đội bóng, trung bình điểm rating của đối thủ, trung bình chênh lệch rating (`rating_diff_avg`), cũng như các giá trị cực tiểu, cực đại và độ lệch chuẩn của chênh lệch rating trong 10 trận đấu gần nhất.
3.  **Tần suất bối cảnh và tính ổn định (Context & Stability Metrics):**
    *   **Bối cảnh sân bãi (Home/Away rate):** Tỷ lệ trận đấu mà đội bóng được chơi trên sân nhà trong lịch sử 3, 5, 10 trận gần nhất.
    *   **Bối cảnh giải đấu (Cup/League Consistency):** Tỷ lệ các trận đấu lịch sử thuộc khuôn khổ đá cúp (`cup_match_rate_10`), số lần thay đổi giải đấu của đội bóng trong 10 trận gần nhất (`league_switch_count_10`).
    *   **Sự ổn định của Huấn luyện viên (Coach Stability):** Tần suất huấn luyện viên hiện tại đồng hành cùng đội bóng trong 10 trận gần nhất (`same_coach_rate_10`), số lượng huấn luyện viên khác nhau đã dẫn dắt đội bóng trong 10 trận gần nhất (`coach_unique_count_10`), và cờ báo hiệu có sự thay đổi huấn luyện viên gần đây (`coach_change_flag`).
    *   **Hiệu suất theo bối cảnh sân thi đấu thực tế:** Tính trung bình số điểm và trung bình số bàn thắng của đội bóng khi thi đấu đúng với vai trò của họ trong trận đấu hiện tại (đội nhà đá sân nhà, đội khách đá sân khách trong 10 trận lịch sử).
4.  **Thông số khoảng cách thời gian phục hồi (Rest Days):**
    *   Tính số ngày nghỉ giữa trận đấu hiện tại và trận đấu lịch sử gần nhất $i$:
        $$\text{days\_since} = \text{match\_date} - \text{history\_match\_date}_i$$
    *   Tạo các đặc trưng khoảng thời gian phục hồi: số ngày nghỉ kể từ trận gần nhất (`days_since_last_match_1`), trung bình số ngày nghỉ trong 3, 5, 10 trận gần nhất, và độ lệch chuẩn số ngày nghỉ.
    *   Nếu phát hiện lỗi ngày lịch sử diễn ra sau ngày trận đấu hiện tại ($\text{days\_since} < 0$), giá trị này sẽ được đưa về dạng khuyết (NaN) và đánh dấu bằng cờ cảnh báo lỗi logic ngày (`has_future_history_flag`).

#### C. Đặc trưng đối chiếu trực tiếp (Relative Matchup Features)
Mô hình cần so sánh tương quan thực tế giữa hai đội bóng tại thời điểm hiện tại. Do đó, mã nguồn sinh ra các đặc trưng hiệu số trực tiếp giữa hai đội:
*   Chênh lệch điểm phong độ trung bình trong các cửa sổ 3, 5, 10 trận:
    $$\text{diff\_points\_avg} = \text{home\_points\_avg} - \text{away\_points\_avg}$$
*   Chênh lệch trung bình bàn thắng, bàn thua, hiệu số bàn thắng giữa hai đội.
*   Chênh lệch trung bình điểm đánh giá sức mạnh (Rating) và hiệu số Rating.
*   Chênh lệch phong độ sân nhà/sân khách tương ứng (`venue_form_diff`).
*   Chênh lệch về độ ổn định của huấn luyện viên (`coach_stability_diff`).
*   Chênh lệch về số ngày nghỉ hồi phục trước trận đấu (`rest_days_diff_1`).

#### D. Đo lường tỷ lệ dữ liệu thiếu (Missingness Features)
Do chuỗi trận đấu lịch sử có thể bị thiếu (ví dụ: đội bóng mới thăng hạng không có đủ dữ liệu lịch sử 10 trận), mã nguồn xây dựng các thuộc tính đo lường độ khuyết:
*   Đếm số lượng trận đấu lịch sử có dữ liệu thực tế về bàn thắng, rating, hoặc huấn luyện viên.
*   Tính tỷ lệ thiếu dữ liệu của đội bóng (`missing_history_rate_goal`, `missing_history_rate_rating`). Các giá trị này giúp mô hình nhận biết được mức độ tin cậy của thông tin lịch sử.

### 3.3. Xử Lý Giá Trị Khuyết (Missing Value Imputation) và Mã Hóa Phân Loại
*   **Đối với LightGBM:**
    *   **Giá trị số (Numerical):** Các giá trị khuyết (NaN) và vô cùng (inf) được giữ nguyên. Thuật toán LightGBM có cơ chế tự động tìm hướng phân nhánh tối ưu cho giá trị thiếu (NaN) trong quá trình xây dựng cây quyết định mà không cần áp dụng các phương pháp điền khuyết như Mean/Median Imputation.
    *   **Giá trị phân loại (Categorical):** Các thuộc tính định danh phân loại (`league_id`, `league_name`, `home_team_coach_id`, `away_team_coach_id` và các mã huấn luyện viên/giải đấu trong lịch sử) được chuyển sang kiểu dữ liệu chuỗi (String), điền các giá trị thiếu bằng nhãn `"__MISSING__"`, và sau đó ép sang kiểu dữ liệu `category` trong Pandas để LightGBM xử lý trực tiếp dưới dạng biến phân loại gốc (Native Categorical Features).
*   **Đối với CatBoost:**
    *   Toàn bộ cột phân loại được ép về dạng chuỗi định danh (String) thông qua hàm phụ trợ `make_catboost_frame` và điền khuyết bằng chuỗi `"__MISSING__"`. Sau đó, chỉ số cột phân loại sẽ được truyền trực tiếp vào tham số `cat_features` khi huấn luyện mô hình.

---

## 4. Thuật Toán, Mô Hình và Quy Trình Huấn Luyện (Algorithms, Models & Training)

Mã nguồn áp dụng kiến trúc Học máy dạng bảng (Tabular Machine Learning) dựa trên phương pháp Ensemble (kết hợp mô hình) của các cây quyết định tăng cường gradient (Gradient Boosted Decision Trees - GBDT).

### 4.1. Các Thuật Toán Sử Dụng
Mã nguồn thiết lập 2 mô hình phân loại mạnh mẽ nhất hiện nay cho dữ liệu dạng bảng:
1.  **LightGBM (LGBMClassifier):** Thuật toán tối ưu hóa cây quyết định dựa trên histogram, huấn luyện cực nhanh và hỗ trợ xử lý dữ liệu khuyết cũng như dữ liệu phân loại trực tiếp hiệu quả.
2.  **CatBoost (CatBoostClassifier):** Thuật toán Gradient Boosting chuyên biệt cho biến phân loại, giảm thiểu overfitting bằng phương pháp huấn luyện Symmetric Trees và thuật toán Ordered Boosting.

### 4.2. Chiến Lược Đánh Giá Mô Hình (Validation Strategy)

Để đảm bảo mô hình có khả năng tổng quát hóa tốt và đo lường điểm số Log-Loss một cách trung thực nhất, mã nguồn áp dụng đồng thời hai chiến lược kiểm thử:

1.  **Stratified K-Fold Cross-Validation (5 Folds) - Kỹ thuật đánh giá chính:**
    *   Tập dữ liệu huấn luyện được chia ngẫu nhiên thành 5 phần (folds) bằng nhau.
    *   Sự phân bổ các lớp mục tiêu (`home`, `draw`, `away`) được giữ nguyên tỉ lệ đồng đều trên cả 5 folds.
    *   Tại mỗi lượt huấn luyện, mô hình được tối ưu trên 4 folds và dự đoán xác suất trên fold còn lại (Out-of-Fold - OOF).
    *   Xác suất dự đoán OOF trên toàn bộ tập dữ liệu huấn luyện được dùng để đánh giá hiệu năng mô hình một cách khách quan nhất và làm cơ sở tối ưu hóa trọng số khi kết hợp mô hình (Ensemble Blending).
2.  **Time-based Holdout Validation - Kỹ thuật chẩn đoán phụ:**
    *   Dữ liệu được sắp xếp theo thời gian và chia thành 2 phần: 80% thời gian đầu dùng để huấn luyện (`train_idx`), và 20% thời gian sau cùng làm tập kiểm thử thời gian (`valid_idx`).
    *   Kỹ thuật này giúp phát hiện xem hiệu năng mô hình có bị suy giảm theo thời gian hay không (Temporal Drift) và kiểm tra khả năng dự đoán các trận đấu diễn ra trong tương lai.

### 4.3. Thiết Lập Siêu Tham Số Huấn Luyện (Hyperparameters)

#### Cấu hình LightGBM:
```python
params = {
    "objective": "multiclass",       # Bài toán phân loại đa lớp
    "num_class": 3,                  # Số lớp đầu ra (home, draw, away)
    "metric": "multi_logloss",       # Hàm mục tiêu tối ưu hóa
    "learning_rate": 0.03,           # Tốc độ học (co nhỏ bước cập nhật cây)
    "num_leaves": 63,                # Số lượng lá tối đa trong một cây quyết định
    "max_depth": -1,                 # Không giới hạn độ sâu tối đa của cây
    "min_child_samples": 50,         # Số lượng mẫu tối thiểu trong một lá để phân nhánh
    "subsample": 0.85,               # Tỷ lệ dòng được chọn ngẫu nhiên để xây dựng mỗi cây
    "subsample_freq": 1,             # Tần suất thực hiện lấy mẫu lại dòng
    "colsample_bytree": 0.85,        # Tỷ lệ thuộc tính được chọn ngẫu nhiên cho mỗi cây
    "reg_alpha": 0.1,                # L1 Regularization (Lasso penalty)
    "reg_lambda": 1.0,               # L2 Regularization (Ridge penalty)
    "n_estimators": 5000,            # Số lượng cây quyết định tối đa
    "random_state": 42,
    "n_jobs": -1                     # Sử dụng tối đa luồng xử lý của CPU
}
```
*   **Tránh Overfitting:** Sử dụng cơ chế Dừng sớm (**Early Stopping sau 200 vòng** lặp liên tiếp không cải thiện Log-Loss trên fold validation).

#### Cấu hình CatBoost:
```python
params = {
    "loss_function": "MultiClass",    # Hàm mất mát phân loại đa lớp
    "eval_metric": "MultiClass",      # Chỉ số đánh giá trên tập validation
    "iterations": 5000,               # Số lượng cây quyết định tối đa
    "learning_rate": 0.03,            # Tốc độ học
    "depth": 6,                       # Độ sâu của cây quyết định đối xứng
    "l2_leaf_reg": 5,                 # L2 Regularization trên giá trị lá
    "random_seed": 42,
    "early_stopping_rounds": 200,     # Dừng sớm sau 200 vòng không cải thiện
    "allow_writing_files": False      # Tắt ghi file log của CatBoost để tối ưu hiệu năng
}
```

### 4.4. Ràng Buộc Hậu Xử Lý Xác Suất (Post-processing)
Sau khi mô hình dự đoán ra ma trận xác suất thô, hàm `normalize_probabilities` được áp dụng để đảm bảo các điều kiện ràng buộc toán học:
1.  **Xử lý giá trị lỗi:** Thay thế các giá trị NaN bằng xác suất phân phối đều $1/3$ ($0.3333$).
2.  **Probability Clipping:** Thu hẹp giá trị xác suất vào khoảng $[\epsilon, 1 - \epsilon]$ với $\epsilon = 10^{-15}$. Bước này vô cùng quan trọng đối với metric Log-Loss: nếu mô hình dự đoán xác suất bằng đúng $0.0$ cho một kết quả thực tế xảy ra, hàm $\log(0.0)$ sẽ tiến tới vô cùng ($-\infty$), làm hỏng hoàn toàn điểm số đánh giá.
3.  **Chuẩn hóa theo dòng (Row-wise Normalization):** Chia mỗi xác suất dự đoán cho tổng xác suất của dòng đó để đảm bảo tổng xác suất của 3 lớp luôn luôn bằng đúng $1.0$.

### 4.5. Chuyển Xác Suất Thành Kết Quả Thắng / Hòa / Thua
Mã nguồn hiện tại bổ sung một tầng hậu xử lý mới để ép bài toán sang hướng dự đoán kết quả cụ thể của trận đấu. Tầng này không thay thế xác suất, mà diễn giải xác suất thành nhãn dễ đọc:

1.  **`probabilities_to_labels(pred_probs, class_order=CLASS_ORDER)`:**
    *   Nhận ma trận xác suất $[N, 3]$.
    *   Chuẩn hóa xác suất bằng `normalize_probabilities`.
    *   Lấy chỉ số có xác suất cao nhất bằng `argmax`.
    *   Ánh xạ chỉ số đó về nhãn `home`, `draw`, hoặc `away`.
2.  **`build_prediction_result_frame(ids, pred_probs, actual=None)`:**
    *   Tạo bảng kết quả dự đoán cho từng trận.
    *   Nếu có nhãn thật `actual`, bảng sẽ có thêm `actual_result` và `is_correct`.
    *   Cột `confidence` là xác suất cao nhất trong ba lớp, thể hiện độ tự tin của dự đoán nhãn.
3.  **`evaluate_result_predictions(y_true, pred_probs)`:**
    *   So sánh `predicted_result` với `target` thật.
    *   Trả về `accuracy`, `balanced_accuracy`, số dòng đánh giá, bảng per-class recall, và confusion matrix.

Điểm quan trọng là phần đánh giá trên train sử dụng **OOF prediction** (`final_oof_pred`), không dùng dự đoán in-sample sau khi model đã học toàn bộ train. Vì vậy, kết quả đúng/sai phản ánh tốt hơn khả năng tổng quát hóa của mô hình.

---

## 5. Kết Quả Thực Nghiệm và Đánh Giá So Sánh (Evaluation & Comparison)

Mã nguồn triển khai phần đánh giá theo hai tầng:

1.  **Tầng xác suất:** Đánh giá chất lượng phân phối xác suất bằng Log-Loss và so sánh với các baseline đơn giản.
2.  **Tầng nhãn kết quả:** Chuyển xác suất thành `predicted_result`, sau đó so với `target` để biết dự đoán thắng/hòa/thua đúng bao nhiêu phần trăm.

### 5.1. So Sánh Với Các Mô Hình Baseline
Để chứng minh tính hiệu quả của mô hình học máy, hiệu năng được so sánh với hai mô hình baseline phổ biến:
1.  **Uniform Prior Baseline (Xác suất đồng đều):** Dự đoán xác suất cố định $p = [1/3, 1/3, 1/3]$ cho tất cả các trận đấu.
2.  **Train Prior Baseline (Tần suất huấn luyện):** Dự đoán xác suất cố định cho mỗi trận dựa trên phân phối nhãn trong tập huấn luyện (tỷ lệ trận thắng của đội nhà, trận hòa và trận thắng của đội khách).

### 5.2. Kết Quả Log-Loss Trên OOF
Các số liệu Log-Loss dưới đây được lấy từ kết quả huấn luyện/đánh giá đã có trong notebook. Log-Loss càng nhỏ càng tốt, vì metric này phạt mạnh những trường hợp mô hình gán xác suất thấp cho kết quả thật.

| Model / Baseline | OOF Log-Loss | Ý nghĩa |
|---|---:|---|
| Uniform 1/3 baseline | 1.098612 | Mỗi trận luôn dự đoán đều `home=draw=away=1/3`; đây là mốc ngẫu nhiên cơ bản. |
| Train prior baseline | 1.073352 | Luôn dự đoán theo phân phối nhãn trong train; tốt hơn uniform vì tận dụng class prior. |
| LightGBM OOF | 1.022997 | Mô hình học được tín hiệu từ feature và cải thiện rõ so với hai baseline đơn giản. |
| CatBoost OOF | 1.005205 | CatBoost cho xác suất tốt hơn LightGBM, đặc biệt nhờ xử lý biến categorical hiệu quả. |
| Final ensemble OOF | 1.005114 | Ensemble cải thiện nhẹ so với CatBoost riêng lẻ; đây là kết quả xác suất tốt nhất trong các kết quả đã có. |

Diễn giải:
*   So với uniform baseline, final ensemble giảm Log-Loss từ **1.098612** xuống **1.005114**, tức mô hình dự đoán phân phối xác suất tốt hơn dự đoán ngẫu nhiên đều.
*   So với train-prior baseline, final ensemble giảm Log-Loss từ **1.073352** xuống **1.005114**, tức mô hình không chỉ học phân phối lớp chung mà còn học được tín hiệu riêng của từng trận.
*   CatBoost gần như chiếm ưu thế trong ensemble vì điểm Log-Loss của CatBoost (**1.005205**) tốt hơn LightGBM (**1.022997**).
*   Log-Loss đánh giá **độ đúng của xác suất**, không chỉ nhãn cuối cùng. Ví dụ một trận thật là `draw`: dự đoán `[home=0.36, draw=0.34, away=0.30]` bị tính là sai về Accuracy vì `argmax` là `home`, nhưng Log-Loss vẫn không quá tệ vì mô hình vẫn gán xác suất đáng kể cho `draw`.

### 5.3. Kết Hợp Mô Hình và Tối Ưu Hóa Trọng Số (Ensemble Blending)
Hàm `optimize_ensemble_weights` được sử dụng để tìm sự kết hợp tối ưu giữa dự đoán OOF của LightGBM và CatBoost:
*   Nếu chỉ có 1 mô hình chạy thành công, trọng số mặc định là $1.0$.
*   Nếu có 2 mô hình chạy thành công, hàm thực hiện tìm kiếm lưới (Grid Search) từ $0.0$ đến $1.0$ với bước nhảy $0.01$ để tìm trọng số $\alpha$ sao cho:
    $$P_{\text{Ensemble}} = \alpha \cdot P_{\text{LightGBM}} + (1 - \alpha) \cdot P_{\text{CatBoost}}$$
    đạt điểm số Log-Loss trên tập OOF thấp nhất.
*   Nếu có nhiều hơn 2 mô hình, thuật toán sẽ lấy mẫu ngẫu nhiên từ phân bổ Dirichlet (3000 lượt thử nghiệm) để tìm ra bộ trọng số tối ưu nhất.

### 5.4. Đánh Giá Dự Đoán Kết Quả Trên Train
Section `## 10. Match Result Prediction & Train Evaluation` trong notebook là nơi theo dõi trực tiếp bài toán mới: mô hình dự đoán trận đấu là `home`, `draw`, hay `away`, rồi so với `target` thật.

Quy trình đánh giá:

1.  Lấy xác suất OOF sau ensemble: `final_oof_pred`.
2.  Chuyển xác suất thành nhãn:
    $$\text{predicted\_result} = \arg\max([p_{\text{home}}, p_{\text{draw}}, p_{\text{away}}])$$
3.  So sánh với nhãn thật:
    $$\text{is\_correct} = \text{predicted\_result} == \text{actual\_result}$$
4.  Lưu kết quả từng trận vào `dataset/train_result_evaluation.csv`.

Các cột quan trọng trong file `train_result_evaluation.csv`:

| Cột | Ý nghĩa |
|---|---|
| `id` | Mã trận đấu |
| `actual_result` | Kết quả thật từ cột `target` |
| `predicted_result` | Kết quả mô hình dự đoán từ xác suất cao nhất |
| `is_correct` | `True` nếu dự đoán đúng, `False` nếu sai |
| `confidence` | Xác suất cao nhất của dự đoán |
| `home`, `draw`, `away` | Xác suất mô hình gán cho từng kết quả |

Với kết quả hiện có sau lượt chạy LightGBM-only gần nhất, tỷ lệ đúng/sai trên OOF train là:

| Metric | Giá trị |
|---|---:|
| Accuracy | 48.86% |
| Balanced Accuracy | 42.05% |
| Số trận đánh giá | 144,290 |

Độ chính xác theo từng lớp thật:

| Actual result | Số trận | Tỷ lệ dự đoán đúng |
|---|---:|---:|
| `home` | 62,616 | 80.01% |
| `draw` | 36,368 | 5.65% |
| `away` | 45,306 | 40.51% |

Phân phối nhãn mà mô hình dự đoán trên train:

| Predicted result | Tỷ lệ |
|---|---:|
| `home` | 69.19% |
| `draw` | 4.67% |
| `away` | 26.14% |

Ý nghĩa của kết quả này:
*   Accuracy tổng thể 48.86% cho biết cứ 100 trận thì mô hình dự đoán đúng khoảng 49 trận.
*   Balanced Accuracy 42.05% thấp hơn Accuracy vì mô hình dự đoán chưa cân bằng giữa ba lớp.
*   Mô hình bắt rất tốt lớp `home`, bắt trung bình lớp `away`, nhưng gần như chưa bắt tốt lớp `draw`.
*   Việc mô hình dự đoán `home` tới 69.19% số trận cho thấy mô hình đang lệch về phía đội nhà thắng. Vì vậy không nên chỉ nhìn Accuracy tổng thể; cần xem thêm per-class recall và confusion matrix.

Mối quan hệ giữa Log-Loss và các metric nhãn:
*   **Log-Loss tốt hơn baseline** cho thấy mô hình đang tạo ra xác suất có ích. Nó biết phân biệt mức độ khả năng giữa `home`, `draw`, và `away` tốt hơn việc đoán đều hoặc đoán theo tỷ lệ train.
*   **Accuracy 48.86%** là kết quả sau khi ép xác suất thành một nhãn duy nhất bằng `argmax`. Khi hai xác suất gần nhau, chỉ cần lớp đúng thấp hơn lớp cao nhất một chút thì Accuracy vẫn tính là sai.
*   **Balanced Accuracy 42.05%** cho thấy chất lượng dự đoán theo nhãn chưa đồng đều. Nguyên nhân là mô hình đang rất mạnh với `home`, nhưng yếu với `draw`.
*   **Home đúng 80.01%** làm Accuracy tổng thể tăng cao vì `home` là lớp phổ biến và mô hình dự đoán `home` nhiều.
*   **Draw đúng 5.65%** cho thấy mặc dù Log-Loss có thể vẫn được cải thiện nhờ mô hình gán một phần xác suất cho `draw`, bước `argmax` hiếm khi chọn `draw` làm nhãn cuối cùng. Đây là lý do Log-Loss tốt không đồng nghĩa với per-class Accuracy của `draw` tốt.
*   **Away đúng 40.51%** cho thấy mô hình có bắt được một phần tín hiệu đội khách thắng, nhưng vẫn còn bị nhầm sang `home` khá nhiều.
*   Nếu mục tiêu sản phẩm là **nộp xác suất**, Log-Loss là metric quan trọng nhất. Nếu mục tiêu sản phẩm là **hiển thị đội thắng/hòa/thua cụ thể**, cần theo dõi thêm Accuracy, Balanced Accuracy, per-class recall và confusion matrix.

### 5.5. Dự Đoán Kết Quả Trên Test
Section `## 10. Match Result Prediction & Train Evaluation` cũng tạo file `dataset/test_result_predictions.csv` cho tập test. File này chứa nhãn dự đoán cụ thể cho từng trận test:

| Cột | Ý nghĩa |
|---|---|
| `id` | Mã trận đấu test |
| `predicted_result` | Kết quả dự đoán: `home`, `draw`, hoặc `away` |
| `confidence` | Xác suất cao nhất của dự đoán |
| `home`, `draw`, `away` | Xác suất dự đoán cho từng kết quả |

Do `test.csv` không có `target` và `score`, mã nguồn **không tính accuracy trên test**. Tập test chỉ dùng để xuất dự đoán.

Phân phối nhãn dự đoán trên test hiện có:

| Predicted result | Tỷ lệ |
|---|---:|
| `home` | 69.38% |
| `draw` | 2.86% |
| `away` | 27.75% |

### 5.6. Thống Kê và Trực Quan Hóa Đầu Ra (Output Quality Insights)
Section `## 11. Output Quality Insights` trong notebook xuất ra các bảng và đồ thị chẩn đoán chất lượng dự đoán:
1.  **Đồ thị Log-loss của OOF vs Baselines (Càng thấp càng tốt):** Trực quan hóa mức độ cải thiện điểm số Log-Loss của LightGBM, CatBoost và mô hình Ensemble so với Uniform Baseline và Train Prior Baseline.
2.  **Đồ thị Xác suất trung bình vs Tần suất thực tế:** So sánh giá trị trung bình của xác suất dự đoán trên tập Test (`home`, `draw`, `away`) so với phân phối nhãn thực tế trên tập Train để kiểm tra xem mô hình có bị lệch phân phối dự đoán (distribution shift) hay không.
3.  **Biểu đồ phân phối xác suất dự đoán (Probability Histogram):** Vẽ lược đồ phân phối xác suất cho từng nhãn kết quả, giúp nhận diện xem mô hình có đưa ra các dự đoán quá tự tin (gần 1.0 hoặc 0.0) hay không.
4.  **Đồ thị phân bố nhãn dự đoán cao nhất (Most Likely Class Distribution):** Thống kê tỷ lệ trận đấu được dự đoán kết quả chiến thắng thuộc về đội nhà, hòa hoặc đội khách (bằng cách lấy nhãn có xác suất lớn nhất trên mỗi dòng).
5.  **Bảng OOF result-label metrics:** Hiển thị Accuracy, Balanced Accuracy, số dòng đánh giá, per-class recall/class accuracy, và confusion matrix.

---

## Tóm Tắt Quy Trình Hoạt Động (End-to-End Pipeline)

```mermaid
graph TD
    A[train.csv & test.csv] --> B[Tiền xử lý: Loại bỏ score/target leakage & chuyển đổi Datetime/Boolean]
    B --> C[Sinh thuộc tính: Thời gian, Thống kê phong độ 3/5/10 trận lịch sử]
    C --> D[Tính toán thuộc tính tương quan: Chênh lệch phong độ Home vs Away]
    D --> E[Xử lý giá trị thiếu & Phân loại định danh cho GBDT]
    E --> F[Chia dữ liệu: 5-Fold Stratified Cross Validation & Time-based Holdout]
    F --> G1[Huấn luyện LightGBM Classifier]
    F --> G2[Huấn luyện CatBoost Classifier]
    G1 --> H1[OOF Predictions & Test Predictions]
    G2 --> H2[OOF Predictions & Test Predictions]
    H1 & H2 --> I[Tối ưu hóa trọng số Ensemble Blending]
    I --> J[Hậu xử lý xác suất: Normalize, Clip & Align theo output_example.csv]
    J --> K1[Lưu submission.csv với xác suất home/draw/away]
    J --> K2[Chuyển xác suất thành predicted_result bằng argmax]
    K2 --> L1[So sánh OOF predicted_result với train.target]
    L1 --> M1[Lưu train_result_evaluation.csv & tính Accuracy/Balanced Accuracy/Confusion Matrix]
    K2 --> M2[Lưu test_result_predictions.csv để xem dự đoán thắng/hòa/thua trên test]
    M1 & M2 & K1 --> N[Vẽ Output Quality Insights và tổng hợp chất lượng mô hình]
```
