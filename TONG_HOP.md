# Tổng hợp Đề tài 5 – Cây quyết định, bagging, boosting: định giá căn hộ chung cư Hà Nội

Nhóm 2: Lê Quang Thọ (232631054), Đặng Phương Nam (232631034) · Cập nhật: 02/12/2026

## Bảng điểm và tiến độ

| Phần | Nội dung | Điểm | Trạng thái |
|---|---|---:|---|
| A | Phát triển phương pháp và cài đặt (NumPy, không dùng hàm huấn luyện dựng sẵn) | 20 | ✅ Xong 4/4 mục (`src/trees/`, 59 test) |
| B | Chứng minh lý thuyết | 25 | ✅ Xong 5/5 (`report/chapters/part_b.tex`) |
| C | Bài tập | 15 | ✅ Xong 4/4 (`report/chapters/part_c.tex`, `scripts/part_c.py`) |
| D | Ứng dụng thực tiễn: định giá căn hộ Hà Nội | 30 | ✅ Xong 5/5 mục (`scripts/d2_enrich.py`, `d4_hpo.py`, `part_d.py`, `models/model_card.md`) |
| — | Báo cáo, tính tái lập và bảo vệ | 10 | 🟨 Đủ chương LaTeX, datasheet, model card, phụ lục AI, `run_all.py`; chờ biên dịch Overleaf & rà soát bảo vệ |
| | **Tổng** | **100** | |

Mốc nộp: **Tuần 1** đề cương + kế hoạch dữ liệu · **Tuần 2** báo cáo tiến độ (xong A, B và bộ dữ liệu D) · **Tuần 3** nộp sản phẩm + bảo vệ.

Ký hiệu: ✅ xong · 🟨 làm dở · ⬜ chưa làm.

---

## Phần A – Cài đặt (20 điểm) ✅

| Mục | Yêu cầu của đề | Đã làm | Tệp |
|---|---|---|---|
| A.1 | CART phân loại (Gini, entropy) và hồi quy (sai số bình phương), cắt tỉa cost-complexity | ✅ Có thêm `sample_weight`, `max_features` theo nút, độ quan trọng đặc trưng | `src/trees/cart.py` |
| A.2 | Bagging, rừng ngẫu nhiên (lấy mẫu đặc trưng tại mỗi nút), sai số ngoài túi (OOB) | ✅ Có đường sai số OOB theo số cây | `src/trees/bagging.py` |
| A.3 | AdaBoost với cây gốc; gradient boosting hồi quy với mất mát bình phương và Huber, hệ số co, lấy mẫu con | ✅ | `src/trees/boosting.py` |
| A.4 | Boosting bậc hai kiểu XGBoost (trọng số lá, độ lợi theo B.4); đối chiếu XGBoost/LightGBM | ✅ Khớp XGBoost đến 1e-4 | `src/trees/xgb_like.py` |

Kiểm chứng: 59 test (`tests/`, gồm 57 test cây và 2 test xử lý dữ liệu Phần D) + `scripts/demo.py` so RMSE với sklearn/xgboost (`results/demo_output.txt`).

Việc còn lại cho Phần A:
- [x] Viết chương "Phương pháp" trong báo cáo (`report/chapters/part_a.tex`, `part_a_demo.tex`): dẫn xuất thuật toán, giải thích các điểm lệch với thư viện (hòa đặc trưng ở nút nhỏ, sklearn ép float32, sklearn tách cả nút thuần, `gamma` của XGBoost = 2γ, entropy log tự nhiên so với log2).
- [ ] Mỗi thành viên đọc và giải thích được toàn bộ mã (hội đồng có thể vấn đáp).

## Phần B – Chứng minh lý thuyết (25 điểm) ✅

Đã viết đủ 5 chứng minh trong `report/chapters/part_b.tex` (biên dịch `report/main.tex` bằng pdfLaTeX trên Overleaf).

| Mục | Phải chứng minh | Gợi ý hướng làm | Đã có kiểm chứng số |
|---|---|---|---|
| B.1 | Gini G(p) = 1 − Σp²ₖ và entropy H(p) = −Σpₖ log pₖ là hàm lõm theo p; suy ra độ giảm tạp chất của mọi phép tách ≥ 0 | Hessian âm bán xác định (hoặc tổng hàm lõm); áp Jensen cho trung bình có trọng số của hai con | Test vét cạn trong `test_cart.py` |
| B.2 | Var((1/B)ΣTᵦ) = ρσ² + (1−ρ)σ²/B; vai trò của lấy mẫu đặc trưng trong rừng ngẫu nhiên | Khai triển phương sai của tổng, tách số hạng đường chéo và ngoài đường chéo | Test "random features decorrelate trees" |
| B.3 | AdaBoost = cộng dồn từng bước cực tiểu mất mát mũ ⇒ αₜ = ½ log((1−εₜ)/εₜ); sai số huấn luyện ≤ ∏2√(εₜ(1−εₜ)) ≤ exp(−2Σγₜ²) | 1{F≠y} ≤ exp(−yF); chuẩn hóa Zₜ = 2√(ε(1−ε)); 1 − x ≤ e⁻ˣ | `test_adaboost_theory_b3`, demo mục 3 |
| B.4 | Với Ω(f) = γT + ½λΣw²ⱼ: w*ⱼ = −Gⱼ/(Hⱼ+λ) và công thức Gain | Khai triển Taylor bậc hai; bài toán bậc hai theo từng wⱼ độc lập | `test_leaf_weight_and_gain_formula_b4` |
| B.5 | P(mẫu không vào bootstrap) = (1−1/n)ⁿ → e⁻¹ ≈ 0,368; suy ra tỷ lệ OOB kỳ vọng | Giới hạn chuẩn (1 − 1/n)ⁿ → e⁻¹ | Demo mục 2: 0,3674 so với 0,3679 |

Việc cần làm:
- [x] Viết 5 chứng minh bằng LaTeX, nêu đủ giả thiết.
- [x] Mỗi chứng minh dẫn sang kết quả số tương ứng (cột cuối) để nối Phần B với Phần A, C.
- [ ] Cả nhóm đọc lại, biên dịch thử trên Overleaf, chuẩn bị trả lời vấn đáp.

## Phần C – Bài tập (15 điểm) ✅

Đã làm đủ 4 bài: lời giải trong `report/chapters/part_c.tex` và `report/chapters/part_c4_results.tex`, số liệu tái lập bằng `python scripts/part_c.py` (→ `results/part_c.json`, hình ở `report/figures/c3_importance.png`, `c4_oob_vs_cv.png`). C.3 và C.4 chạy trên dữ liệu chung cư 2024 (12.141 tin).

| Mục | Yêu cầu | Trạng thái | Tệp |
|---|---|---|---|
| C.1 | Dựng tay cây độ sâu 2 trên 14 mẫu PlayTennis (Quinlan 1986) theo độ lợi thông tin (nat); so với Gini và CART | ✅ Đã trình bày và đối chiếu code | `scripts/part_c.py`, `report/chapters/part_c.tex` |
| C.2 | Ba vòng AdaBoost tay trên x = 1..10, y = (+,+,+,−,−,−,+,+,+,−): ε = 0,3/0,2143/0,1818; α = 0,4236/0,6496/0,7520 | ✅ Khớp `trees.AdaBoostClassifier` 4 chữ số | `scripts/part_c.py`, `report/chapters/part_c.tex` |
| C.3 | Thêm cột ID ngẫu nhiên nhiều giá trị: so sánh MDI (hạng 3), hoán vị (hạng 25), SHAP (hạng 12) | ✅ Có bảng và hình đối chiếu | `scripts/part_c.py`, `report/figures/c3_importance.png` |
| C.4 | Sai số OOB theo số cây (1–100 cây, 5 seed) đối chiếu sai số CV 5 phần gập | ✅ Có bảng và hình đối chiếu | `scripts/part_c.py`, `report/figures/c4_oob_vs_cv.png` |

## Phần D – Định giá căn hộ chung cư Hà Nội (30 điểm) ✅

| Mục | Yêu cầu của đề | Đã làm | Tệp |
|---|---|---|---|
| D.1 Thu thập | ≥ 5.000 tin trong ≥ 4 tuần; tuân thủ điều khoản/robots.txt; lưu thời điểm thu thập | ✅ Kiểm tra 10 nguồn (`docs/NGUON_DU_LIEU.md`): các nguồn lớn chặn bot hoặc cấm sao chép nên nhóm quyết định **không crawl tự động và không gửi email xin phép**, dùng bộ dữ liệu công bố 2024 TN8203 (15.145 tin thô, 6 tuần 31/01–11/03/2024, có ngày đăng và trích dẫn) + mẫu bổ sung thủ công | `scripts/fetch_tn8203.py`, `src/housing.py`, `data/manual/listings.csv`, `docs/NGUON_DU_LIEU.md` |
| D.2 Làm sạch và làm giàu | Bỏ trùng gần đúng; xử lý giá "thỏa thuận"; chuẩn hóa Phường/Xã 2025; geocode; đặc trưng OSM | ✅ Lọc ngoại lai + tách giá thỏa thuận + bỏ trùng gần đúng (`12.141 → 9.642` tin); ánh xạ 57 Phường/Xã 2025 (bảng Dorabot CC BY 4.0 + địa chỉ OSM); geocode Nominatim theo dự án (1.184 bộ, ≤ 1 req/s, cache); 4 đặc trưng OSM (Hồ Gươm, 20 ga metro, công viên, trường học trong 1 km) | `src/housing.py`, `scripts/d2_enrich.py`, `data/processed/enriched.csv`, `results/d2_enrich.json`, `tests/test_housing.py` |
| D.3 Mô hình hóa | Biến mục tiêu `log(giá/m²)`; so sánh hedonic tuyến tính, CART, RF, boosting bậc hai (nhóm & thư viện) | ✅ So sánh đủ 7 mô hình (mốc trung bình, hedonic Ridge, CART, RF nhóm/sklearn, boosting bậc hai nhóm/XGBoost) trên 28 đặc trưng | `scripts/part_d.py`, `scripts/part_d_baseline.py`, `results/part_d.json`, `report/chapters/part_d.tex` |
| D.4 Tối ưu siêu tham số | So sánh tìm kiếm lưới, tìm kiếm ngẫu nhiên, Optuna TPE cùng ngân sách; dừng sớm; ≥ 5 seed | ✅ Ngân sách 30 lần thử × 5 seed, dừng sớm 50 vòng trên CV 3 phần gập theo phường của tập huấn luyện; không đụng tập kiểm tra | `scripts/d4_hpo.py`, `results/d4_hpo.json`, `results/d4_best_params.json`, `report/figures/d4_hpo.png`, `report/chapters/part_d_hpo.tex` |
| D.5 Đánh giá và diễn giải | CV theo khối không gian; tập kiểm tra theo thời gian; RMSE log, MAPE; ablation OSM; SHAP, PDP; thảo luận | ✅ CV 5 phần gập theo Phường/Xã 2025 (59 nhóm, Boosting nhóm tốt nhất RMSE 0,2613); kiểm tra tuần cuối (1.433 tin, 5 seed, RF nhóm RMSE 0,1610 / MAPE 11,2%); ablation có/không OSM; TreeSHAP + PDP; phân tích giới hạn và giá rao vs giao dịch | `scripts/part_d.py`, `scripts/make_tables.py`, `results/part_d.json`, `report/figures/d5_*.png`, `report/chapters/part_d_results.tex`, `models/model_card.md` |

## Báo cáo, tính tái lập và bảo vệ (10 điểm) 🟨

| Yêu cầu | Trạng thái | Tệp / Việc còn lại |
|---|---|---|
| Báo cáo LaTeX 25–40 trang, trình bày đầy đủ chứng minh | ✅ Đã viết đủ toàn bộ chương (`notation`, `intro`, `part_a`, `part_a_demo`, `part_b`, `part_c`, `part_c4_results`, `part_d`, `part_d_hpo`, `part_d_results`, `part_d_tables`, `conclusion`, `appendix`) và báo cáo tuần (`tuan1.tex`, `tuan2.tex`, `tuan2_data.tex`) | Biên dịch `report/main.tex`, `tuan1.tex`, `tuan2.tex` trên Overleaf (pdfLaTeX) để kiểm tra số trang (25–40) và cảnh báo |
| Kho mã Git + tệp môi trường + script tái lập | ✅ Repo [github.com/NamYmPOH/ML](https://github.com/NamYmPOH/ML), `requirements.txt`, `pyproject.toml`, 59 test, `scripts/demo.py`, `scripts/run_all.py` (tái lập toàn bộ Phần C, D, bảng và test) | Rà soát `git diff` rồi commit/push |
| Thẻ dữ liệu (datasheet) | ✅ `data/datasheet.md` (và tóm tắt trong `report/chapters/appendix.tex`) | Đã xong |
| Thẻ mô hình (model card) | ✅ `models/model_card.md` (gồm cả phân tích sai số theo `Quận/Huyện`) | Đã xong |
| Kết quả mean ± std (≥ 5 lần chạy / 5 phần gập), không rò rỉ | ✅ Áp dụng thống nhất cho Phần A, C, D; bảng LaTeX sinh tự động từ `results/*.json` qua `scripts/make_tables.py` | Đã xong |
| Khai báo phạm vi dùng công cụ AI trong phụ lục | ✅ Đã có mục trong `report/chapters/appendix.tex` | Nhóm tự rà soát lại đoạn đánh dấu `*[Nhóm rà soát...]*` cho đúng thực tế trước khi nộp |
| Bảo vệ: hội đồng vấn đáp từng thành viên | ⬜ | Mỗi người nắm cả phần của người kia; tập trả lời về chứng minh B.1–B.5, điểm lệch thư viện, thiết kế D.1–D.5 |

---

## Việc cần làm tiếp theo trước khi nộp

1. **Biên dịch trên Overleaf** (`report/main.tex`, `tuan1.tex`, `tuan2.tex`, Compiler: pdfLaTeX): kiểm tra độ dài 25–40 trang và sửa nếu có `undefined reference` hoặc `Overfull \hbox`.
2. **Nhóm tự rà soát phần khai báo AI** trong `report/chapters/appendix.tex` và kiểm tra lại toàn bộ báo cáo.
3. **Review `git diff`, commit và push** các thay đổi lên kho Git.
4. **Chuẩn bị vấn đáp** cho cả hai thành viên (cài đặt Phần A, chứng minh Phần B, bài tập Phần C, quy trình & giới hạn Phần D).
