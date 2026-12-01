# Đề tài 5 – Cây quyết định, bagging, boosting: định giá căn hộ chung cư Hà Nội

Nhóm 2: Lê Quang Thọ (232631054), Đặng Phương Nam (232631034).
Kế hoạch: [docs/KE_HOACH.md](docs/KE_HOACH.md) · Nguồn dữ liệu: [docs/NGUON_DU_LIEU.md](docs/NGUON_DU_LIEU.md)

## Cài đặt

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
python -m pytest                                          # chạy toàn bộ kiểm thử
```

## Tái lập toàn bộ kết quả

```bash
python scripts/run_all.py      # ~2 giờ lần đầu (geocode có cache, chạy lại nhanh hơn nhiều)
```

| Bước | Script | Đầu ra |
|---|---|---|
| D.1 tải dữ liệu công bố 2024 (TN8203, cố định commit) | `scripts/fetch_tn8203.py` | `data/external/tn8203/` |
| D.2 phường/xã 2025, geocode Nominatim (≤ 1 req/s, cache), OSM | `scripts/d2_enrich.py` | `data/processed/enriched.csv`, `results/d2_enrich.json` |
| Phần C | `scripts/part_c.py` | `results/part_c.json`, `report/figures/c3_*, c4_*` |
| D.4 lưới / ngẫu nhiên / Optuna TPE, cùng ngân sách 30, 5 seed | `scripts/d4_hpo.py` | `results/d4_hpo.json`, `d4_best_params.json`, `report/figures/d4_hpo.png` |
| D.3 + D.5 so sánh mô hình, CV theo phường 2025, kiểm tra tuần cuối, SHAP, PDP | `scripts/part_d.py` | `results/part_d.json`, `report/figures/d5_*.png` |
| Bảng LaTeX từ kết quả | `scripts/make_tables.py` | `report/chapters/part_d_tables.tex`, `report/tuan2_data.tex` |

Báo cáo: `report/main.tex` (cuối kỳ), `report/tuan1.tex` (đề cương + kế hoạch dữ liệu), `report/tuan2.tex`
(tiến độ). Biên dịch bằng pdfLaTeX (Overleaf). Thẻ dữ liệu: `data/datasheet.md`; thẻ mô hình: `models/model_card.md`.
Quy ước ký hiệu theo đề: `log` = logarit tự nhiên, `\E`, `\Pr`, `x^\star`, `(t)_+`.

Các test đối chiếu với scikit-learn tự bỏ qua (`skipped`) nếu không import được sklearn.

## Tiến độ Phần A (cài đặt bằng NumPy)

| Mục | Tệp | Trạng thái |
|---|---|---|
| A.1 CART (Gini, entropy, MSE, cắt tỉa cost-complexity) | `src/trees/cart.py` | xong |
| A.2 Bagging, rừng ngẫu nhiên, OOB | `src/trees/bagging.py` | xong |
| A.3 AdaBoost, gradient boosting (bình phương, Huber) | `src/trees/boosting.py` | xong |
| A.4 Boosting bậc hai kiểu XGBoost | `src/trees/xgb_like.py` | xong |

## Ghi chú cài đặt CART

- Tìm ngưỡng: sắp xếp từng đặc trưng một lần mỗi nút, dùng tổng tích lũy để tính tạp chất của mọi vị trí tách trong O(n) → O(d·n log n) mỗi nút.
- Ngưỡng là trung điểm hai giá trị liên tiếp; `x <= ngưỡng` đi sang trái (như scikit-learn).
- Entropy dùng log tự nhiên (sklearn dùng log2): phép tách giống hệt, còn tạp chất và các giá trị alpha cắt tỉa bằng của sklearn nhân ln 2.
- Kiểm thử (`tests/test_cart.py`, 25 test): so với tìm kiếm vét cạn, ví dụ tính tay, trọng số nguyên ≡ nhân bản dòng, tính chất đường cắt tỉa; đối chiếu sklearn về phân hoạch lá, dự đoán, xác suất, đường cắt tỉa (alpha và tạp chất) và độ quan trọng đặc trưng.
- Vì sao không so dự đoán trên dữ liệu mới với sklearn ở cây sâu: khi hai đặc trưng tách ra đúng cùng một nhóm mẫu (chi phí bằng nhau tuyệt đối), sklearn chọn theo thứ tự đặc trưng ngẫu nhiên, nên chính sklearn với `random_state` khác nhau cũng lệch nhau 2–6% dự đoán. Ngoài ra sklearn ép X về float32 và đôi khi tách cả nút thuần (tạp chất 4e-16); test xử lý cả hai.
- Tốc độ (15.000 × 30, hồi quy): `max_depth=8` 0,3 s; cây đầy đủ `min_samples_leaf=5` 1,3 s (sklearn 0,2 s).
## Ghi chú bagging / rừng ngẫu nhiên

- Mẫu bootstrap truyền vào cây dưới dạng `sample_weight` = số lần rút (như scikit-learn); mẫu có số lần 0 là ngoài túi.
- `oob_score_` (R² cho hồi quy, độ chính xác cho phân loại), `oob_prediction_` / `oob_decision_function_`, và `oob_errors_[b]` = sai số OOB sau b+1 cây (dùng cho bài C.4).
- `oob_count_.mean() / B` ≈ (1-1/n)ⁿ ≈ e⁻¹ (kiểm chứng B.5 trong test).
- Đối chiếu sklearn chỉ có thể theo thống kê (bộ sinh số ngẫu nhiên khác nhau): RMSE kiểm tra lệch ≤ 3%, `oob_score_` lệch ≤ 0,02.
- Mặc định `max_features` như sklearn: "sqrt" cho phân loại, 1.0 cho hồi quy (tức bằng bagging); với dữ liệu nhà nên tinh chỉnh (Breiman gợi ý p/3 cho hồi quy).

## Ghi chú boosting

- **AdaBoost** hai lớp, cây gốc cực tiểu *sai số có trọng số* (AdaBoost gốc; sklearn chọn cây gốc theo Gini có trọng số nên chỉ so được theo độ chính xác, lệch ≤ 3 điểm %). Lưu `estimator_errors_` (ε_t), `estimator_weights_` (α_t = ½ ln((1−ε)/ε)), `sample_weights_` (D_t), `train_errors_`, `error_bounds_` (∏2√(ε(1−ε))) để làm bài C.2 và kiểm chứng B.3.
- Bài C.2 chạy bằng code: ε = 0,3 / 0,2143 / 0,1818; α = 0,4236 / 0,6496 / 0,7520; sai số huấn luyện 0,3 → 0,3 → 0 (cận 0,917 → 0,752 → 0,580).
- **Gradient boosting** hồi quy: mất mát bình phương (F₀ = trung bình) hoặc Huber (F₀ = trung vị, δ = phân vị `alpha` của |phần dư| mỗi vòng, giá trị lá theo Friedman 2001); `learning_rate`, `subsample` (không hoàn lại), `staged_predict` cho dừng sớm.
- Đối chiếu sklearn: mất mát bình phương khớp `train_score_` đến 1e-8 và dự đoán trên tập huấn luyện; Huber khớp vòng đầu đến 1e-3, sau 100 vòng lệch tích lũy (sklearn tính phân vị có trọng số theo cách riêng) nên chỉ so chất lượng.

## Ghi chú boosting bậc hai (A.4)

- `XGBLikeRegressor` (mất mát bình phương hoặc pseudo-Huber) và `XGBLikeClassifier` (logistic, hai lớp): trọng số lá w* = −G/(H+λ) và Gain theo B.4, tham lam chính xác, `min_child_weight`, `subsample`, `colsample_bytree`, `eval_set` + `predict(X, n_trees=k)` cho dừng sớm.
- Như XGBoost: mở rộng nút khi độ lợi dương, sau đó cắt tỉa từ dưới lên các nút có Gain < 0 (giữ được phép tách yếu nếu bên dưới có phép tách mạnh).
- **Quy ước γ:** XGBoost bỏ hệ số ½ khi so với `gamma`, nên `gamma` của XGBoost = 2γ trong công thức B.4. Test đối chiếu xác nhận điều này.
- Đối chiếu XGBoost 3.4 (`tree_method="exact"`): bình phương, pseudo-Huber và logistic khớp đến 1e-4 trên tập huấn luyện (XGBoost tính ở float32).
- Kiểm tra trường hợp đặc biệt: mất mát bình phương với λ = 0 trùng gradient boosting bậc nhất của A.3; 1 cây, η = 1, λ = 0 trùng CART.

## Ghi chú chung

- `sample_weight` có sẵn để dùng cho AdaBoost; `max_features` lấy mẫu đặc trưng tại mỗi nút để dùng cho rừng ngẫu nhiên.
