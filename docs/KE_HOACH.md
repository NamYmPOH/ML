# Kế hoạch thực hiện – Đề tài 5: Cây quyết định, bagging, boosting – Định giá căn hộ chung cư tại Hà Nội

Nhóm 2: Lê Quang Thọ (232631054), Đặng Phương Nam (232631034)

Thang điểm: A 20 · B 25 · C 15 · D 30 · Báo cáo/tái lập/bảo vệ 10.
Tiến độ theo đề: **Tuần 1** nộp đề cương + kế hoạch dữ liệu · **Tuần 2** báo cáo tiến độ (xong A, B và bộ dữ liệu D) · **Tuần 3** nộp sản phẩm + bảo vệ.

---

## 0. Nguyên tắc chung (áp dụng cho mọi phần)

- **Mã Phần A tự viết bằng NumPy**, không gọi `fit` của sklearn/xgboost bên trong. Thư viện chỉ dùng để đối chiếu.
- **Tái lập:** cố định seed; mọi kết quả báo cáo dạng **trung bình ± độ lệch chuẩn trên ≥ 5 seed hoặc 5 fold**; siêu tham số chỉ chọn trên tập kiểm định, không bao giờ trên tập kiểm tra.
- **Repo TN8203/Hanoi-Housing-Prices-Prediction là của nhóm khác (2024).** Nếu dùng dữ liệu hay ý tưởng làm sạch của họ thì trích dẫn rõ trong báo cáo và datasheet. Không chép code; tự viết lại.
- **Khai báo AI:** ghi phạm vi dùng công cụ AI vào phụ lục báo cáo (đề bắt buộc). Mỗi thành viên phải tự giải thích được mọi chứng minh và đoạn mã (hội đồng sẽ vấn đáp).

## 1. Cấu trúc repo dự kiến

```
de5-housing/
├── README.md                # cách cài, cách chạy lại toàn bộ
├── environment.yml / requirements.txt
├── Makefile hoặc run_all.sh # tái lập: data → features → train → eval → figures
├── src/
│   ├── trees/               # PHẦN A
│   │   ├── cart.py          # CART phân loại + hồi quy, cost-complexity pruning
│   │   ├── bagging.py       # Bagging + RandomForest + OOB
│   │   ├── adaboost.py      # AdaBoost với decision stump
│   │   ├── gbm.py           # Gradient boosting: loss bình phương + Huber, shrinkage, subsample
│   │   └── xgb_like.py      # Boosting bậc hai (G, H, λ, γ) theo B.4
│   ├── data/                # PHẦN D: crawl, làm sạch, dedup, chuẩn hóa địa chỉ, geocode, OSM
│   ├── features/
│   └── experiments/         # HPO, đánh giá, SHAP/PDP
├── tests/                   # đối chiếu với sklearn/xgboost (pytest)
├── notebooks/exercises/     # PHẦN C
├── data/                    # raw/ interim/ processed/ (+ datasheet.md)
├── models/model_card.md
└── report/                  # LaTeX 25–40 trang
```

## 2. Phần A – Cài đặt (20đ)

| # | Việc | Kiểm chứng (tests/) |
|---|------|---------------------|
| A.1 | CART: tiêu chí Gini, entropy (phân loại), MSE (hồi quy); tìm ngưỡng tối ưu bằng sắp xếp + tổng tích lũy (O(n log n) mỗi đặc trưng); `max_depth`, `min_samples_leaf`; cost-complexity pruning (tính dãy α, weakest-link) | Trên cùng dữ liệu, cây không cắt tỉa trùng dự đoán với `DecisionTreeRegressor/Classifier` (cùng tiêu chí, không ngẫu nhiên đặc trưng); dãy `ccp_alphas` khớp `cost_complexity_pruning_path` |
| A.2 | Bagging + Random Forest (`max_features` lấy ngẫu nhiên tại **mỗi nút**), dự đoán OOB và sai số OOB | Sai số OOB và sai số test cùng bậc với `RandomForestRegressor(oob_score=True)`; tỷ lệ OOB ≈ 0,368 (khớp B.5) |
| A.3 | AdaBoost (SAMME nhị phân) với stump; GBM hồi quy loss bình phương và Huber, `learning_rate`, `subsample` | AdaBoost khớp ví dụ tay C.2; GBM loss bình phương khớp `GradientBoostingRegressor` cùng tham số (sai lệch nhỏ) |
| A.4 | Boosting bậc hai: `w* = -G/(H+λ)`, `Gain` theo B.4, `γ` cắt nhánh, `min_child_weight` | So với `xgboost` (`tree_method="exact"`, cùng λ, γ, depth, lr): RMSE và dự đoán gần trùng |

Đầu ra cho báo cáo: bảng so sánh RMSE/thời gian huấn luyện giữa cài đặt của nhóm và thư viện trên một bộ dữ liệu chuẩn (vd. California Housing) và trên dữ liệu Phần D.

## 3. Phần B – Chứng minh (25đ)

| # | Nội dung | Ý chính |
|---|----------|---------|
| B.1 | Gini, entropy lõm theo p ⇒ độ giảm tạp chất ≥ 0 | Hessian âm bán xác định / tổng hàm lõm; áp bất đẳng thức Jensen cho trung bình có trọng số của con |
| B.2 | Var(trung bình B ước lượng) = ρσ² + (1−ρ)σ²/B | Khai triển hiệp phương sai; lấy mẫu đặc trưng giảm ρ |
| B.3 | AdaBoost = forward stagewise với loss mũ; α_t = ½ ln((1−ε)/ε); cận sai số huấn luyện ∏ 2√(ε(1−ε)) ≤ exp(−2Σγ²) | 1{F≠y} ≤ exp(−yF); chuẩn hóa Z_t; 1−x ≤ e^{−x} |
| B.4 | Trọng số lá tối ưu và Gain của XGBoost | Taylor bậc 2, bậc hai theo từng w_j độc lập |
| B.5 | P(mẫu không vào bootstrap) = (1−1/n)ⁿ → e⁻¹ | Giới hạn chuẩn; suy ra tỷ lệ OOB kỳ vọng |

Viết thẳng bằng LaTeX trong `report/`, mỗi chứng minh nêu đủ giả thiết.

## 4. Phần C – Bài tập (15đ)

| # | Việc | Gắn với |
|---|------|---------|
| C.1 | Cây độ sâu 2 trên 14 mẫu PlayTennis (Quinlan 1986): tính tay info gain, so với Gini; chạy lại bằng CART của nhóm để kiểm | A.1, B.1 |
| C.2 | Ba vòng AdaBoost tay trên x = 1..10; bảng ε_t, α_t, trọng số, sai số; kiểm bằng `adaboost.py` | A.3, B.3 |
| C.3 | Thêm cột ID ngẫu nhiên nhiều giá trị: so sánh importance theo tạp chất, permutation importance, SHAP | A.2, D.5 |
| C.4 | Sai số OOB theo số cây vs sai số CV | A.2, B.5 |

## 5. Phần D – Ứng dụng (30đ)

### D.1 Thu thập dữ liệu
> **Phương án D.1 cuối cùng (đã chốt sau khi đánh giá nguồn ngày 29/11/2026 – xem [NGUON_DU_LIEU.md](NGUON_DU_LIEU.md)):** `batdongsan.com.vn` và `nhatot` chặn bot hoặc cấm trong điều khoản; `homedy`, `mogi`, `alonhadat` yêu cầu đồng ý bằng văn bản. Theo quy định của đề, nhóm quyết định **không crawl tự động và không gửi email xin phép**, mà dùng bộ dữ liệu công bố 2024 của [TN8203](https://github.com/TN8203/Hanoi-Housing-Prices-Prediction) (15.145 tin thô từ batdongsan.com.vn, đăng 31/01–11/03/2024, đủ 6 tuần $\ge 4$ tuần, có trích dẫn và không phát hành lại) kết hợp mẫu nhập tay `data/manual/listings.csv` (`scripts/fetch_tn8203.py`, `src/housing.py`). ✅ **Đã xong.**

- **Không lưu dữ liệu cá nhân:** bỏ tên/số điện thoại người đăng và mô tả tự do (`src/housing.py`).

### D.2 Làm sạch và làm giàu ✅ **Đã xong (`scripts/d2_enrich.py`, `src/housing.py`)**
1. Trùng lặp: bỏ trùng gần đúng theo khóa (dự án + số phòng ngủ + diện tích làm tròn 1 m² + `log(giá/m²)` làm tròn 0,01, giữ tin đăng muộn nhất), giảm 12.141 → 9.642 tin.
2. Chuẩn hóa giá & ngoại lai: lọc diện tích 15–500 m², giá/m² trong phân vị 0,5%–99,5%; tin giá "thỏa thuận" tách riêng ở `eng_chungcu_thoathuan.csv`.
3. **Địa chỉ theo đơn vị hành chính cấp xã sau sắp xếp 2025:** ánh xạ phường/xã cũ → 57 phường/xã mới (59 nhóm kể cả 2 nhóm khuyết phường) từ bảng mở Dorabot (CC BY 4.0) + địa chỉ OSM cho phường cũ bị chia tách.
4. Mã hóa địa lý: tọa độ theo dự án bằng Nominatim (≤ 1 request/giây, User-Agent riêng, cache `data/external/osm/nominatim_cache.json`).
5. Đặc trưng không gian từ OpenStreetMap (Overpass, tải một lần): khoảng cách tới Hồ Gươm, ga đường sắt đô thị gần nhất (20 ga tuyến 2A & trên cao tuyến 3), công viên gần nhất và số trường học trong bán kính 1 km.

Đầu ra: `data/processed/enriched.csv`, `results/d2_enrich.json`, `data/datasheet.md`.

### D.3 Mô hình hóa ✅ **Đã xong (`scripts/part_d.py`)**
- **Biến mục tiêu: `log(giá/m²)`.**
- So sánh: mốc trung bình · hồi quy hedonic tuyến tính (Ridge trên đặc trưng đã mã hóa) · CART (nhóm) · rừng ngẫu nhiên (nhóm & sklearn) · tăng cường bậc hai (nhóm & XGBoost) trên 28 đặc trưng.

### D.4 Tối ưu siêu tham số ✅ **Đã xong (`scripts/d4_hpo.py`)**
- So sánh **grid search, random search, Optuna TPE với cùng ngân sách 30 lần thử** trên cùng miền 7 tham số (`results/d4_hpo.json`, `results/d4_best_params.json`, `report/figures/d4_hpo.png`).
- Dừng sớm (50 vòng không cải thiện) trên CV 3 phần gập theo phường của tập huấn luyện; không chạm tới tập kiểm tra.
- Lặp mỗi phương pháp với 5 seed (`0..4`); vẽ đường "điểm tốt nhất theo số lần thử" kèm dải ± std.

### D.5 Đánh giá và diễn giải ✅ **Đã xong (`scripts/part_d.py`, `scripts/make_tables.py`)**
- **Tập kiểm tra theo thời gian:** tuần thu thập cuối cùng (từ 04/03/2024, 1.433 tin), 5 seed.
- **CV theo khối không gian:** `group_kfold` nhóm theo Phường/Xã 2025, 5 fold (59 nhóm).
- Chỉ số: RMSE trên thang log, MAPE trên giá/m²; mean ± std (`results/part_d.json`), kiểm định đóng góp có/không OSM.
- Diễn giải: TreeSHAP (XGBoost, `d5_shap.png`) + PDP (rừng ngẫu nhiên nhóm, `d5_pdp.png`) cho khoảng cách Hồ Gươm, diện tích, khoảng cách ga metro, khoảng cách công viên.
- Thảo luận & tài liệu: `report/chapters/part_d_results.tex`, `models/model_card.md`.

## 6. Lịch làm việc và phân công

Phân công đề xuất, nhóm tự điều chỉnh. Tham khảo: Thọ phụ trách cây/bagging, Nam phụ trách boosting; dữ liệu và báo cáo làm chung.

| Thời gian | Lê Quang Thọ | Đặng Phương Nam | Mốc nộp |
|-----------|--------------|-----------------|---------|
| **Tuần 1** | Kiểm tra robots.txt/ToS các nguồn; viết crawler + lịch chạy hằng ngày; bắt đầu crawl | Dựng repo, môi trường, khung test; A.1 CART | **Đề cương + kế hoạch dữ liệu** (dùng file này rút gọn) |
| | B.1, B.2, B.5 | B.3, B.4 | |
| **Tuần 2** | A.2 Bagging/RF/OOB; C.1, C.4 | A.3 AdaBoost/GBM, A.4 boosting bậc hai; C.2 | |
| | D.2 làm sạch, dedup, địa chỉ 2025, geocode, OSM | Bảng đối chiếu A với thư viện | **Báo cáo tiến độ: xong A, B + bộ dữ liệu D** |
| **Tuần 3** | D.3–D.4 mô hình + HPO | D.5 đánh giá, SHAP/PDP; C.3 | |
| | Datasheet; viết chương dữ liệu | Model card; viết chương phương pháp/kết quả | |
| | Ghép báo cáo LaTeX, script `run_all`, tập bảo vệ (mỗi người nắm phần của người kia) | | **Nộp + bảo vệ** |

## 7. Rủi ro và cách xử lý

| Rủi ro | Xử lý |
|--------|-------|
| Nguồn chặn crawl hoặc ToS không cho phép | Dùng dữ liệu đã công bố (có trích dẫn) + bổ sung thủ công; ghi rõ trong datasheet |
| Không đủ 4 tuần thu thập trước hạn | Crawl từ ngày đầu; ghép với dữ liệu công bố cũ; nêu rõ giới hạn |
| CART/boosting tự viết chạy chậm trên ~5–15 nghìn mẫu | Vector hóa tìm ngưỡng; giới hạn số ngưỡng (histogram/phân vị) và ghi rõ là biến thể; dùng bản thư viện cho HPO lớn, bản của nhóm cho so sánh chính |
| Bảng ánh xạ phường/xã 2025 thiếu | Ánh xạ theo tọa độ (point-in-polygon với ranh giới mới nếu có) hoặc ánh xạ thủ công cho các phường gặp nhiều |
| Rò rỉ dữ liệu (tin trùng nằm cả train và test) | Dedup trước khi chia; chia theo thời gian và theo phường |

## 8. Danh sách kiểm tra trước khi nộp

- [ ] Báo cáo LaTeX 25–40 trang (đã đủ nội dung A, B, C, D, Kết luận, Phụ lục; cần biên dịch trên Overleaf để kiểm tra số trang & cảnh báo)
- [x] Repo Git + `requirements.txt` / `pyproject.toml` + `scripts/run_all.py` chạy lại được từ dữ liệu thô
- [x] `tests/` (59 test) đối chiếu Phần A và xử lý dữ liệu Phần D đều qua
- [x] Script tải/làm giàu dữ liệu + `data/datasheet.md`
- [x] Model card (`models/model_card.md`)
- [x] Mọi kết quả có mean ± std (5 seed / 5 fold)
- [x] Phụ lục khai báo dùng công cụ AI (`report/chapters/appendix.tex` – nhóm tự rà soát câu đánh dấu)
- [x] Trích dẫn mọi nguồn dữ liệu/code bên ngoài (TN8203, Dorabot, OpenStreetMap)
