# Tổng hợp Đề tài 5 – Cây quyết định, bagging, boosting: định giá căn hộ chung cư Hà Nội

Nhóm 2: Lê Quang Thọ (232631054), Đặng Phương Nam (232631034) · Cập nhật: 30/11/2026

## Bảng điểm và tiến độ

| Phần | Nội dung | Điểm | Trạng thái |
|---|---|---:|---|
| A | Phát triển phương pháp và cài đặt (NumPy, không dùng hàm huấn luyện dựng sẵn) | 20 | ✅ Xong 4/4 mục |
| B | Chứng minh lý thuyết | 25 | ✅ Xong 5/5 (`report/chapters/part_b.tex`) |
| C | Bài tập | 15 | ✅ Xong 4/4 (`report/chapters/part_c.tex`, `scripts/part_c.py`) |
| D | Ứng dụng thực tiễn: định giá căn hộ Hà Nội | 30 | 🟨 Có dữ liệu nền 2024 (TN8203) + kết quả sơ bộ; chưa có dữ liệu mới |
| — | Báo cáo, tính tái lập và bảo vệ | 10 | 🟨 Có repo, test, khung LaTeX (B, C); thiếu chương A, D |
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

Kiểm chứng: 57 test (`tests/`) + `scripts/demo.py` so RMSE với sklearn/xgboost.

Việc còn lại cho Phần A:
- [ ] Viết chương "Phương pháp" trong báo cáo: dẫn xuất thuật toán, giải thích các điểm lệch với thư viện (hòa đặc trưng ở nút nhỏ, sklearn ép float32, sklearn tách cả nút thuần, `gamma` của XGBoost = 2γ, entropy log tự nhiên so với log2).
- [ ] Mỗi thành viên đọc và giải thích được toàn bộ mã (hội đồng có thể vấn đáp).

## Phần B – Chứng minh lý thuyết (25 điểm) ✅

Đã viết đủ 5 chứng minh trong `report/chapters/part_b.tex` (biên dịch `report/main.tex` bằng pdfLaTeX trên Overleaf).

| Mục | Phải chứng minh | Gợi ý hướng làm | Đã có kiểm chứng số |
|---|---|---|---|
| B.1 | Gini G(p) = 1 − Σp²ₖ và entropy H(p) = −Σpₖ log pₖ là hàm lõm theo p; suy ra độ giảm tạp chất của mọi phép tách ≥ 0 | Hessian âm bán xác định (hoặc tổng hàm lõm); áp Jensen cho trung bình có trọng số của hai con | Test vét cạn trong `test_cart.py` |
| B.2 | Var((1/B)ΣTᵦ) = ρσ² + (1−ρ)σ²/B; vai trò của lấy mẫu đặc trưng trong rừng ngẫu nhiên | Khai triển phương sai của tổng, tách số hạng đường chéo và ngoài đường chéo | Test "random features decorrelate trees" |
| B.3 | AdaBoost là cộng dồn từng bước cực tiểu mất mát mũ ⇒ αₜ = ½ ln((1−εₜ)/εₜ); sai số huấn luyện ≤ ∏2√(εₜ(1−εₜ)) ≤ exp(−2Σγₜ²) | 1{F≠y} ≤ exp(−yF); chuẩn hóa Zₜ = 2√(ε(1−ε)); 1 − x ≤ e⁻ˣ | `test_adaboost_theory_b3`, demo mục 3 |
| B.4 | Với Ω(f) = γT + ½λΣw²ⱼ: w*ⱼ = −Gⱼ/(Hⱼ+λ) và công thức Gain | Khai triển Taylor bậc hai; bài toán bậc hai theo từng wⱼ độc lập | `test_leaf_weight_and_gain_formula_b4` |
| B.5 | P(mẫu không có trong mẫu bootstrap cỡ n) = (1−1/n)ⁿ → e⁻¹ ≈ 0,368; suy ra tỷ lệ OOB kỳ vọng | Giới hạn chuẩn (1 − 1/n)ⁿ → e⁻¹ | Demo mục 2: 0,3674 so với 0,3679 |

Việc cần làm:
- [x] Viết 5 chứng minh bằng LaTeX, nêu đủ giả thiết.
- [x] Mỗi chứng minh dẫn sang kết quả số tương ứng (cột cuối) để nối Phần B với Phần A, C.
- [ ] Cả nhóm đọc lại, biên dịch thử trên Overleaf, chuẩn bị trả lời vấn đáp.

## Phần C – Bài tập (15 điểm) ✅

Đã làm đủ 4 bài: lời giải trong `report/chapters/part_c.tex`, số liệu tái lập bằng `python scripts/part_c.py` (→ `results/part_c.json`, hình ở `report/figures/`). C.3 và C.4 chạy trên dữ liệu chung cư 2024. Bảng dưới là kế hoạch ban đầu, giữ lại để đối chiếu.

| Mục | Yêu cầu | Đã có | Việc cần làm |
|---|---|---|---|
| C.1 | Dựng tay cây độ sâu 2 trên bảng 14 mẫu PlayTennis (Quinlan 1986) theo độ lợi thông tin; so với Gini | ⬜ | Tính tay; mã hóa dữ liệu phân loại và chạy CART của nhóm để đối chiếu |
| C.2 | Ba vòng AdaBoost tay trên x = 1..10, y = (+,+,+,−,−,−,+,+,+,−): báo cáo εₜ, αₜ, phân phối trọng số, sai số huấn luyện | ✅ Số liệu từ code: ε = 0,3/0,2143/0,1818; α = 0,4236/0,6496/0,7520; sai số 0,3 → 0,3 → 0 | Trình bày lời giải tay, đối chiếu với code |
| C.3 | Thêm một biến ngẫu nhiên nhiều giá trị (vd. mã định danh); so sánh độ quan trọng theo tạp chất, hoán vị và SHAP | 🟨 Có `feature_importances_` | Viết thêm độ quan trọng hoán vị; SHAP dùng thư viện `shap`; chạy thí nghiệm |
| C.4 | Sai số OOB theo số cây, đối chiếu sai số kiểm định chéo | ✅ Có số liệu (demo mục 2) | Vẽ đồ thị, chạy với ≥ 5 seed, viết nhận xét |

## Phần D – Định giá căn hộ chung cư Hà Nội (30 điểm) 🟨

| Mục | Yêu cầu của đề | Trạng thái | Việc cần làm |
|---|---|---|---|
| D.1 Thu thập | ≥ 5.000 tin rao bán căn hộ trong ≥ 4 tuần; tuân thủ điều khoản/robots.txt; mỗi bản ghi lưu thời điểm thu thập | 🟨 Đã kiểm tra 10 nguồn (`docs/NGUON_DU_LIEU.md`): batdongsan, nhatot không crawl tự động được; homedy, mogi, alonhadat cần xin phép | Gửi email xin phép; dùng dữ liệu công bố 2024 (TN8203, có trích dẫn) làm nền; bổ sung thủ công; hỏi giảng viên về yêu cầu 4 tuần |
| D.2 Làm sạch và làm giàu | Loại trùng lặp (cả gần đúng giữa các nguồn); chuẩn hóa giá, xử lý giá "thỏa thuận"; chuẩn hóa địa chỉ theo đơn vị hành chính cấp xã sau sắp xếp 2025; mã hóa địa lý; đặc trưng không gian từ OpenStreetMap (khoảng cách tới trung tâm, ga đường sắt đô thị, trường học, công viên) | ⬜ | Tìm bảng ánh xạ phường/xã cũ → mới; geocode theo dự án (Nominatim ≤ 1 req/s, có cache); tải OSM một lần qua Overpass |
| D.3 Mô hình hóa | Biến mục tiêu log(giá/m²); so sánh hồi quy hedonic tuyến tính, rừng ngẫu nhiên, gradient boosting (bản của nhóm và thư viện) | 🟨 Mô hình đã sẵn từ Phần A | Viết hồi quy hedonic; chạy so sánh khi có dữ liệu |
| D.4 Tối ưu siêu tham số | So sánh tìm kiếm lưới, tìm kiếm ngẫu nhiên, Optuna TPE với cùng ngân sách; dừng sớm; báo cáo độ biến thiên theo seed | 🟨 Có `staged_predict`, `eval_set` cho dừng sớm | Viết script HPO; ≥ 5 seed mỗi phương pháp |
| D.5 Đánh giá và diễn giải | CV theo khối không gian (nhóm theo phường/xã); tập kiểm tra theo thời gian (tuần cuối); MAPE và RMSE trên thang log; SHAP và đồ thị phụ thuộc riêng phần; thảo luận giá rao ≠ giá giao dịch | ⬜ | `GroupKFold` theo phường; SHAP/PDP; viết phần thảo luận |

## Báo cáo, tính tái lập và bảo vệ (10 điểm) 🟨

| Yêu cầu | Trạng thái | Việc cần làm |
|---|---|---|
| Báo cáo LaTeX 25–40 trang, trình bày đầy đủ chứng minh | ⬜ | Dựng khung LaTeX: Giới thiệu, Phương pháp (A), Lý thuyết (B), Bài tập (C), Ứng dụng (D), Kết luận, Phụ lục |
| Kho mã Git + tệp môi trường + script tái lập | 🟨 Có repo [github.com/NamYmPOH/ML](https://github.com/NamYmPOH/ML), `requirements.txt`, 57 test, `scripts/demo.py` | Thêm script chạy lại toàn bộ Phần D từ dữ liệu thô |
| Dữ liệu hoặc script thu thập + thẻ dữ liệu (datasheet) | ⬜ | Viết `data/datasheet.md` (nguồn, giấy phép, thời gian, cách làm sạch, giới hạn) |
| Thẻ mô hình (model card) cho mô hình Phần D | ⬜ | Viết `models/model_card.md` |
| Kết quả dạng trung bình ± độ lệch chuẩn trên ≥ 5 lần chạy/5 phần gập; siêu tham số chỉ chọn trên tập kiểm định | 🟨 Demo đã dùng CV 5 phần gập | Áp dụng cho mọi bảng kết quả Phần C, D |
| Khai báo phạm vi dùng công cụ AI trong phụ lục | ⬜ | Viết phụ lục khai báo |
| Bảo vệ: hội đồng có thể vấn đáp từng thành viên về mọi chứng minh, mọi đoạn mã | ⬜ | Mỗi người nắm cả phần của người kia; tập trả lời các câu hỏi về điểm lệch với thư viện |

---

## Việc ưu tiên tiếp theo

1. **Gửi email xin phép** homedy, mogi, alonhadat và **hỏi giảng viên** về yêu cầu "≥ 5.000 tin trong ≥ 4 tuần" – việc chặn đường lớn nhất của Phần D (30 điểm).
2. **Viết chứng minh B.1–B.5** (25 điểm, là mốc báo cáo tiến độ tuần 2).
3. **Làm C.1, C.3** và hoàn thiện C.2, C.4.
4. **Dựng khung báo cáo LaTeX** và viết dần chương Phương pháp từ Phần A đã xong.
