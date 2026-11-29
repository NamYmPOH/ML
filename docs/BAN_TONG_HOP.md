# Bản tổng hợp – chuẩn bị báo cáo tiến độ (Đề tài 5)

Đọc trong ~10 phút trước buổi báo cáo. Gồm: đã làm gì, con số chính, trình bày thế nào, và các câu hỏi hội đồng hay hỏi kèm cách trả lời.

- Slide: https://claude.ai/artifact/KFiuu9aTPesFisCgxHPAmk (12 trang, có ghi chú người nói ở mỗi trang)
- Mã nguồn: https://github.com/NamYmPOH/ML
- Bảng trạng thái chi tiết từng mục: [TONG_HOP.md](../TONG_HOP.md)

## 1. Một câu tóm tắt

Nhóm đã tự cài đặt bằng NumPy toàn bộ họ mô hình cây (CART, bagging, rừng ngẫu nhiên, AdaBoost, gradient boosting, boosting bậc hai kiểu XGBoost), khớp với scikit-learn/XGBoost; đã viết xong 5 chứng minh Phần B và 4 bài tập Phần C có kiểm chứng số; Phần D đã có dữ liệu nền (12 141 tin chung cư Hà Nội 2024) và kết quả sơ bộ, còn thiếu dữ liệu mới và các đặc trưng không gian.

## 2. Tiến độ theo thang điểm

| Phần | Điểm | Trạng thái | Sản phẩm |
|---|---:|---|---|
| A. Cài đặt | 20 | ✅ Xong | `src/trees/` (4 tệp), 57 test |
| B. Chứng minh | 25 | ✅ Xong | `report/chapters/part_b.tex` |
| C. Bài tập | 15 | ✅ Xong | `report/chapters/part_c.tex`, `scripts/part_c.py` |
| D. Ứng dụng | 30 | 🟨 Đang làm | dữ liệu nền + `scripts/part_d_baseline.py` |
| Báo cáo, tái lập | 10 | 🟨 Đang làm | repo, test, khung LaTeX |

## 3. Con số chính cần nhớ

**Phần A** (dữ liệu diabetes, RMSE CV 5 phần gập, nhóm / thư viện):
CART 61,93 / 61,60 · rừng ngẫu nhiên 55,77 / 55,89 · gradient boosting 55,48 / 55,51 · boosting bậc hai 55,53 / XGBoost 55,54.
Boosting bậc hai khớp XGBoost đến 10⁻⁴ trên từng dự đoán.

**Phần B** – kiểm chứng số: tỷ lệ ngoài túi 0,3674 so với lý thuyết (1−1/n)ⁿ = 0,3675 → e⁻¹ = 0,3679.

**Phần C**
- C.1: gốc là Outlook (IG 0,247 bit; Gini 0,116); cây ID3 độ sâu 2 đúng 14/14, CART nhị phân cùng độ sâu 12/14.
- C.2: ε = 0,300 / 0,214 / 0,182; α = 0,424 / 0,650 / 0,752; sai số huấn luyện 0,3 → 0,3 → 0.
- C.3: cột ID vô nghĩa xếp **thứ 3/25 theo MDI**, **cuối (25/25) theo hoán vị**, 12/25 theo SHAP.
- C.4: tại 100 cây, RMSE OOB 0,195 so với CV 0,198 (xem mục 5).

**Phần D** (sơ bộ): rừng ngẫu nhiên của nhóm RMSE 0,247 trên log giá/m², MAPE 19,5%, kiểm định theo phường (xem mục 5).

## 4. Trình tự trình bày (khoảng 8–10 phút)

1. **Trang 1–2 (1 phút):** đề tài, bảng tiến độ – A, B, C xong (60 điểm), D đang làm.
2. **Trang 3–5 (3 phút):** Phần A. Nhấn mạnh: tự cài từ đầu, 57 test, khớp thư viện. Trang 5 trả lời trước câu "vì sao không trùng 100%".
3. **Trang 6 (1,5 phút):** Phần B – mỗi chứng minh có số kiểm chứng. Nhắc cầu nối: B.4 với λ = 0 cho đúng gradient boosting bậc nhất, và code A.4 trùng A.3.
4. **Trang 7–9 (2 phút):** Phần C. Điểm hay nhất là C.3 (cột ID vô nghĩa đứng thứ 3 theo MDI) và C.4 (vì sao OOB cao hơn CV khi ít cây).
5. **Trang 10–11 (1,5 phút):** dữ liệu và kết quả sơ bộ Phần D; nhấn mạnh chia theo phường cho sai số cao hơn chia ngẫu nhiên.
6. **Trang 12 (1 phút):** việc còn lại và câu hỏi xin ý kiến thầy về yêu cầu thu thập 4 tuần.

## 5. Kết quả mới nhất (C.4 và Phần D sơ bộ)

**C.4 – OOB so với CV** (rừng 100 cây trên dữ liệu chung cư, RMSE trên log giá/m², 5 seed):

| Số cây | 1 | 5 | 20 | 50 | 100 |
|---|---|---|---|---|---|
| OOB | 0,281 | 0,249 | 0,207 | 0,198 | **0,195** |
| CV 5 phần gập | 0,277 | 0,215 | 0,201 | 0,199 | **0,198** |

Điểm cần nói: khi ít cây, OOB cao hơn CV vì sau b cây mỗi mẫu chỉ nằm ngoài túi của khoảng 0,37·b cây (B.5); từ khoảng 50 cây hai đường trùng nhau.

**Phần D sơ bộ** (12 141 tin 2024, CV 5 phần gập **theo phường/xã**, mục tiêu log giá/m²):

| Mô hình | RMSE log | MAPE giá/m² |
|---|---|---|
| Trung bình (mốc) | 0,323 | 26,1% |
| Hồi quy hedonic tuyến tính | 0,271 | 21,6% |
| CART cắt tỉa (nhóm) | 0,276 | 21,9% |
| **Rừng ngẫu nhiên (nhóm)** | **0,247** | **19,5%** |
| Rừng ngẫu nhiên (sklearn) | 0,247 | 19,5% |
| Boosting bậc hai (nhóm) | 0,250 | 19,8% |
| XGBoost (thư viện) | 0,248 | 19,7% |

Điểm cần nói:
- Mô hình của nhóm ngang thư viện trên bài toán thật.
- Tổ hợp cây tốt hơn hồi quy hedonic khoảng 9% RMSE.
- **Chia theo phường khó hơn chia ngẫu nhiên**: cùng rừng ngẫu nhiên, RMSE 0,200 khi chia ngẫu nhiên (C.3) nhưng 0,247 khi chia theo phường → đúng lý do đề bắt kiểm định theo khối không gian (giá nhà các tin cùng phường tương quan với nhau).
- Sai số ~20% còn cao: chưa có khoảng cách tới trung tâm, ga đường sắt đô thị (OpenStreetMap) và chưa tối ưu siêu tham số.

## 6. Câu hỏi hội đồng có thể hỏi

**Vì sao cây của nhóm không trùng 100% với sklearn?**
Ba lý do đã kiểm tra bằng thí nghiệm: (1) khi hai đặc trưng tách ra đúng cùng một nhóm mẫu (hay gặp ở nút nhỏ), chi phí bằng nhau tuyệt đối và sklearn chọn theo thứ tự đặc trưng ngẫu nhiên – chính sklearn đổi `random_state` cũng lệch 2–6% dự đoán; (2) sklearn ép X về float32; (3) sklearn đôi khi tách cả nút đã thuần vì tạp chất tính ra 4·10⁻¹⁶ thay vì 0. Vì vậy test so *phân hoạch mẫu huấn luyện vào lá*, và phân hoạch trùng khớp.

**Tham số `gamma` của XGBoost có đúng là γ trong công thức B.4 không?**
Không: XGBoost bỏ hệ số ½ khi so độ lợi với `gamma`, nên `gamma` của XGBoost = 2γ. Test với γ = 0,5 phải truyền `gamma = 1.0` cho XGBoost mới khớp.

**Tìm ngưỡng tách nhanh thế nào?**
Mỗi nút sắp xếp từng đặc trưng một lần, rồi dùng tổng tích lũy để tính tạp chất của mọi vị trí tách trong O(n). Tổng O(d·n log n) mỗi nút. 15 000 × 30: cây đầy đủ 1,3 giây (sklearn 0,2 giây, viết bằng C).

**Vì sao AdaBoost của nhóm khác sklearn?**
Nhóm chọn cây gốc cực tiểu *sai số có trọng số* – đúng thuật toán gốc và đúng chứng minh B.3. sklearn chọn cây gốc theo Gini có trọng số. Độ chính xác lệch dưới 3 điểm %.

**Vì sao entropy dùng log tự nhiên?**
Theo quy ước ký hiệu của đề. Phép tách không đổi khi đổi cơ số; chỉ tạp chất và alpha cắt tỉa nhân thêm ln 2 so với sklearn (log₂).

**Rừng ngẫu nhiên giảm phương sai thế nào? (B.2)**
Var = ρσ² + (1−ρ)σ²/B. Thêm cây chỉ khử số hạng thứ hai; số hạng ρσ² chỉ giảm khi các cây ít tương quan, nên phải lấy mẫu đặc trưng ở mỗi nút.

**Vì sao không dùng MDI để giải thích mô hình giá nhà? (C.3)**
MDI tính trên dữ liệu huấn luyện và thiên lệch về biến nhiều giá trị: cột ID vô nghĩa đứng thứ 3. Độ quan trọng hoán vị trên tập kiểm tra đặt nó cuối cùng. Phần D sẽ dùng hoán vị và SHAP.

**Dữ liệu lấy từ đâu, có hợp lệ không?**
Đã kiểm tra robots.txt và điều khoản của 10 trang. batdongsan có Cloudflare chặn bot, nhatot cấm trong điều khoản → không crawl. Nhóm dùng bộ dữ liệu đã công bố (TN8203, 2024, có trích dẫn, không phát hành lại – đúng như đề cho phép) và đang xin phép homedy, mogi, alonhadat.

**Có dùng AI không?**
Có, sẽ khai báo phạm vi trong phụ lục báo cáo theo yêu cầu của đề. Mỗi thành viên phải tự giải thích được mọi chứng minh và đoạn mã.

## 7. Việc còn lại

1. Gửi email xin phép 3 trang tin rao; hỏi thầy về yêu cầu "≥ 5 000 tin trong ≥ 4 tuần".
2. Phần D: thời điểm thu thập, địa chỉ theo đơn vị hành chính 2025, đặc trưng OpenStreetMap, so sánh lưới/ngẫu nhiên/TPE, kiểm tra theo tuần cuối, SHAP + PDP.
3. Báo cáo: chương Phương pháp (A) và Ứng dụng (D), datasheet, model card, phụ lục AI; biên dịch trên Overleaf.
