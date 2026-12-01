# Model Card – Mô hình định giá căn hộ chung cư Hà Nội (Đề tài 5)

Theo khung *Model Cards for Model Reporting* (Mitchell và cộng sự, 2019).

## 1. Thông tin mô hình (Model Details)

- **Tên mô hình:** Bộ dự đoán `log(giá/m²)` căn hộ chung cư rao bán tại Hà Nội (nhóm thuật toán tăng cường gradient bậc hai và rừng ngẫu nhiên).
- **Nhóm thực hiện:** Nhóm 2 – Lê Quang Thọ (232631054), Đặng Phương Nam (232631034), bài tập lớn môn Học máy (12/2026).
- **Mô hình đại diện được báo cáo:**
  - `XGBoost (thư viện, tham số D.4)` (`xgboost.XGBRegressor`, `tree_method="hist"`), được dùng cho kiểm thử nhanh, HPO và diễn giải TreeSHAP chính xác (`pred_contribs`).
  - Bản cài đặt từ đầu của nhóm: `trees.XGBLikeRegressor` (A.4) và `trees.RandomForestRegressor` (A.2) trong `src/trees/`, dùng cùng không gian đặc trưng và cho hiệu năng tương đương.
- **Siêu tham số tối ưu của mô hình tăng cường (`results/d4_best_params.json`):**
  Chọn từ 15 lần chạy tối ưu siêu tham số (30 lần thử/lần chạy, dừng sớm 50 vòng, CV 3 phần gập theo Phường/Xã 2025 trên tập huấn luyện; không chạm tới tập kiểm tra tuần cuối):
  - `max_depth`: `9`
  - `learning_rate` ($\eta$): `0.029253`
  - `min_child_weight`: `3.2679`
  - `subsample`: `0.5729`
  - `colsample_bytree`: `0.6482`
  - `reg_lambda` ($\lambda$): `1.0070`
  - `gamma`: `0.06190` (với `XGBLikeRegressor` của nhóm dùng $\gamma = 0.03095$ theo quy ước $2\gamma$ ở Phần A.4/B.4)
  - `n_estimators`: `208`
  - Validation RMSE tốt nhất khi chọn (CV 3 phần gập theo phường): `0.2679`
- **Biến đầu ra:** $y = \log(\text{giá}/\text{m}^2)$, trong đó $\log$ là logarit tự nhiên và giá tính bằng triệu đồng/m². Giá/m² dự đoán thu được qua $e^{\hat y}$.

## 2. Mục đích sử dụng (Intended Use)

- **Phù hợp:**
  - Nghiên cứu học thuật, đánh giá và so sánh các mô hình cây (CART, rừng ngẫu nhiên, tăng cường gradient bậc hai) với hồi quy hedonic tuyến tính trên dữ liệu bất động sản đô thị.
  - Minh họa quy trình phòng ngừa rò rỉ dữ liệu (bỏ trùng gần đúng trước khi chia, kiểm định chéo theo khối không gian, kiểm tra theo thời gian) và phương pháp diễn giải (TreeSHAP, PDP).
- **Không phù hợp / Cấm dùng ngoài phạm vi:**
  - **Không** dùng làm công cụ thẩm định giá thương mại, định giá thế chấp ngân hàng, tư vấn mua bán thực tế hay xác định giá giao dịch chính thức.
  - **Không** suy diễn giá giao dịch thực tế từ đầu ra của mô hình (mô hình học trên *giá rao bán*).

## 3. Dữ liệu huấn luyện và đánh giá (Factors & Data)

Xem mô tả đầy đủ trong thẻ dữ liệu [`data/datasheet.md`](../data/datasheet.md).

- **Nguồn dữ liệu:** 15.145 tin rao bán chung cư Hà Nội từ bộ dữ liệu công bố 2024 của Thảo, Anh, Tâm ([TN8203](https://github.com/TN8203/Hanoi-Housing-Prices-Prediction), commit `5529654`, đăng từ 31/01 đến 11/03/2024).
- **Kích thước sau tiền xử lý:** 12.141 tin sau lọc ngoại lai (diện tích 15–500 m², giá/m² trong phân vị 0,5%–99,5%) → **9.642 tin sau bỏ trùng gần đúng**.
- **Không gian đặc trưng (28 đặc trưng):**
  - 24 đặc trưng từ tin rao: diện tích, số phòng ngủ, số toilet, tầng (`Thấp`/`Trung`/`Cao`), cờ nội thành, 7 biến phân loại mã hóa số nguyên theo tần suất (`Quận/Huyện`, `Pháp lý`, `Nội thất`, `Loại hình chung cư`, `Loại tin`, `Hướng nhà`, `Hướng ban công`), 12 cờ tiện ích nhị phân. Không dùng tên/SĐT người đăng, không dùng mô tả tự do hay tên dự án.
  - 4 đặc trưng không gian từ OpenStreetMap (`scripts/d2_enrich.py`): khoảng cách tới Hồ Gươm, ga đường sắt đô thị gần nhất, công viên gần nhất (km) và số trường học trong bán kính 1 km.
- **Hai giao thức đánh giá:**
  1. **Không gian (Spatial CV):** kiểm định chéo 5 phần gập nhóm theo 59 đơn vị `Phường/Xã 2025` (57 phường/xã sau Nghị quyết 1656/NQ-UBTVQH15 và 2 nhóm khuyết phường theo quận).
  2. **Thời gian (Temporal Split):** huấn luyện trên 8.209 tin đăng trước 04/03/2024, kiểm tra trên **1.433 tin** đăng ở tuần cuối (từ 04/03/2024), lặp 5 hạt giống (`0..4`).

## 4. Chỉ số đánh giá (Metrics & Quantitative Evaluation)

Thước đo: RMSE trên thang $\log$ và $\mathrm{MAPE} = \frac{1}{n}\sum_i |e^{\hat y_i}-e^{y_i}|/e^{y_i}$ (%) trên giá/m² thực, báo cáo trung bình $\pm$ độ lệch chuẩn (`results/part_d.json`).

### 4.1. So sánh mô hình trên đủ 28 đặc trưng

| Mô hình | Không gian RMSE ($\log$) | Không gian MAPE (%) | Thời gian RMSE ($\log$) | Thời gian MAPE (%) | Thời gian chạy (s) |
|---|---:|---:|---:|---:|---:|
| Trung bình (mốc) | 0,3348 ± 0,0342 | 27,5 ± 5,1 | 0,3310 ± 0,0000 | 25,8 ± 0,0 | 0,0 |
| Hedonic tuyến tính | 0,2836 ± 0,0200 | 23,0 ± 2,2 | 0,2645 ± 0,0000 | 20,9 ± 0,0 | 0,1 |
| CART (nhóm) | 0,3396 ± 0,0254 | 27,0 ± 2,2 | 0,2068 ± 0,0000 | 14,8 ± 0,0 | 11,8 |
| Rừng ngẫu nhiên (nhóm) | 0,2644 ± 0,0248 | 20,1 ± 1,4 | **0,1610 ± 0,0007** | **11,2 ± 0,1** | 314,9 |
| Boosting bậc hai (nhóm, D.4) | **0,2613 ± 0,0233** | **20,0 ± 1,6** | 0,1639 ± 0,0015 | 11,7 ± 0,1 | 162,3 |
| Rừng ngẫu nhiên (sklearn) | 0,2635 ± 0,0234 | 20,1 ± 1,4 | 0,1666 ± 0,0005 | 11,6 ± 0,0 | 1,7 |
| XGBoost (thư viện, D.4) | 0,2640 ± 0,0267 | 20,1 ± 1,6 | 0,1654 ± 0,0011 | 11,9 ± 0,1 | 2,6 |

### 4.2. Đóng góp của 4 đặc trưng không gian OSM

| Mô hình | Không gian (Không OSM) | Không gian (Có OSM) | Thời gian (Không OSM) | Thời gian (Có OSM) |
|---|---:|---:|---:|---:|
| Hedonic tuyến tính | 0,2780 ± 0,0183 | 0,2836 ± 0,0200 | 0,2645 ± 0,0000 | 0,2645 ± 0,0000 |
| Rừng ngẫu nhiên (nhóm) | 0,2563 ± 0,0190 | 0,2644 ± 0,0248 | 0,2063 ± 0,0006 | 0,1610 ± 0,0007 |
| XGBoost (thư viện, D.4) | 0,2575 ± 0,0185 | 0,2640 ± 0,0267 | 0,2040 ± 0,0006 | 0,1654 ± 0,0011 |

### 4.3. Phân tích sai số theo nhóm (`Quận/Huyện`, tập kiểm tra thời gian)

Đánh giá riêng cho `XGBoost (thư viện, tham số D.4)` trên 1.433 tin tập kiểm tra thời gian, trung bình ± độ lệch chuẩn qua 5 hạt giống (`0..4`).
*Lưu ý tái lập:* bảng này được tính một lần ngoài `scripts/part_d.py` và chưa nằm trong `results/part_d.json`; các nhóm nhỏ (n < 50) chỉ mang tính tham khảo.

| Quận/Huyện | Số tin ($n$) | RMSE ($\log$) | MAPE (%) |
|---|---:|---:|---:|
| Nam Từ Liêm | 315 | 0,1381 ± 0,0018 | 11,2 ± 0,1 |
| Cầu Giấy | 200 | 0,1390 ± 0,0008 | 10,0 ± 0,1 |
| Thanh Xuân | 170 | 0,1714 ± 0,0017 | 12,1 ± 0,1 |
| Hà Đông | 121 | 0,1377 ± 0,0010 | 10,2 ± 0,1 |
| Hoàng Mai | 95 | 0,1401 ± 0,0020 | 11,0 ± 0,1 |
| Tây Hồ | 92 | 0,2315 ± 0,0013 | 16,9 ± 0,1 |
| Long Biên | 91 | 0,1253 ± 0,0010 | 9,3 ± 0,1 |
| Bắc Từ Liêm | 87 | 0,1762 ± 0,0038 | 13,5 ± 0,3 |
| Gia Lâm | 47 | 0,0812 ± 0,0015 | 6,5 ± 0,2 |
| Hai Bà Trưng | 45 | 0,2002 ± 0,0059 | 14,5 ± 0,4 |
| Đống Đa | 45 | 0,3045 ± 0,0087 | 22,6 ± 0,9 |
| Ba Đình | 38 | 0,3236 ± 0,0092 | 24,2 ± 0,8 |
| Thanh Trì | 37 | 0,0977 ± 0,0035 | 7,1 ± 0,3 |
| Hoài Đức | 34 | 0,1026 ± 0,0014 | 8,6 ± 0,1 |
| Đông Anh | 11 | 0,0564 ± 0,0054 | 4,7 ± 0,6 |
| Hoàn Kiếm | 5 | 0,1255 ± 0,0157 | 12,0 ± 1,6 |

**Nhận xét theo nhóm:** Sai số thấp hơn rõ rệt tại các quận/huyện có nhiều khu đô thị mới hoặc dự án quy mô lớn tương đối đồng nhất (`Đông Anh` MAPE 4,7%, `Gia Lâm` 6,5%, `Thanh Trì` 7,1%, `Hoài Đức` 8,6%, `Long Biên` 9,3%, `Cầu Giấy` 10,0%, `Hà Đông` 10,2%), trong khi các quận nội thành cũ có quỹ căn hộ phân tán, đa dạng chất lượng và nhiều khu tập thể/chung cư mini xen kẽ có sai số cao hơn hẳn (`Ba Đình` MAPE 24,2%, `Đống Đa` 22,6%, `Tây Hồ` 16,9%, `Hai Bà Trưng` 14,5%).

## 5. Cân nhắc đạo đức và giới hạn (Ethical Considerations & Limitations)

- **Quyền riêng tư và giấy phép:** Không lưu hoặc sử dụng tên, số điện thoại người đăng và văn bản mô tả tự do. Không phát hành lại tập dữ liệu gốc (do kho TN8203 không gắn giấy phép); mọi dữ liệu phụ trợ tuân thủ CC BY 4.0 (Dorabot) và ODbL (OpenStreetMap).
- **Thiên lệch giá rao:** Giá rao bán thường cao hơn giá giao dịch thực tế; cờ tiện ích do người bán tự khai nên không đồng nhất.
- **Độ phủ không gian và thời gian:** Chỉ thu từ một sàn (batdongsan.com.vn) trong 6 tuần đầu năm 2024 (tập trung chủ yếu vào 3 tuần cuối); không đại diện cho biến động thị trường dài hạn. Các ga trên cao tuyến metro số 3 mở thương mại vào 08/2024 (sau thời điểm tin rao), và toàn bộ dữ liệu đi trước đợt sắp xếp đơn vị hành chính cấp xã 07/2025.
- **Giới hạn kỹ thuật:** Khoảng 24,6% số tin chỉ geocode được ở cấp phường hoặc tâm quận, làm nhiễu đặc trưng khoảng cách OSM. Mã hóa số nguyên theo tần suất cho biến `Quận/Huyện` hoạt động kém khi gặp quận hoàn toàn mới trong kiểm định theo không gian (là nguyên nhân khiến CART đơn lẻ có RMSE không gian cao hơn mốc trung bình). Hiệu năng trên khu vực hoàn toàn chưa từng thấy (RMSE ~0,26, MAPE ~20%) kém hơn rõ rệt so với dự đoán tin mới ở các dự án đã biết (RMSE ~0,16, MAPE ~11–12%).
