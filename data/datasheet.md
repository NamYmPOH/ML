# Datasheet – Dữ liệu căn hộ chung cư Hà Nội dùng cho Phần D (Đề tài 5)

Theo khung "Datasheets for Datasets" (Gebru và cộng sự, 2021), rút gọn.

## 1. Động cơ
- **Mục đích:** học tập (bài tập lớn môn Học máy) – dự đoán log(giá/m²) của căn hộ chung cư rao bán ở Hà Nội và so sánh các mô hình cây.
- **Người tạo bộ dữ liệu gốc:** Nguyễn Phương Thảo, Lê Thị Quỳnh Anh, Kiều Thanh Tâm (2024), kho [TN8203/Hanoi-Housing-Prices-Prediction](https://github.com/TN8203/Hanoi-Housing-Prices-Prediction), commit `5529654`.
- **Người làm giàu, xử lý:** Nhóm 2 (Lê Quang Thọ, Đặng Phương Nam).

## 2. Thành phần
- **Đơn vị:** một tin rao bán căn hộ chung cư.
- **Kích thước:** 15.145 tin thô → 12.141 tin có giá sau lọc (diện tích 15–500 m², giá/m² trong phân vị 0,5–99,5%) → **9.642 tin sau bỏ trùng gần đúng** (dùng cho Phần D).
- **Thời gian đăng:** 31/01/2024 – 11/03/2024 (6 tuần; phân bố không đều, phần lớn trong 3 tuần cuối). Tuần cuối (đăng từ 04/03/2024, 1.433 tin) là tập kiểm tra theo thời gian.
- **Biến mục tiêu:** `log(Mức giá)`, giá tính bằng triệu đồng/m², log là logarit tự nhiên.
- **Đặc trưng (28):** diện tích, số phòng ngủ, số toilet, tầng (thấp/trung/cao), nội thành; 7 biến phân loại mã hóa số nguyên theo tần suất (quận/huyện, pháp lý, nội thất, loại hình, loại tin, hướng nhà, hướng ban công); 12 cờ nhị phân trích từ tin (gần trường, chợ, bệnh viện, công viên, bể bơi, gym, chỗ đỗ ô tô, thoáng, hiện đại, bán gấp, lô góc, hỗ trợ vay); 4 đặc trưng không gian từ OSM (khoảng cách tới Hồ Gươm, ga đường sắt đô thị, công viên gần nhất; số trường trong 1 km).
- **Nhóm không gian:** Phường/Xã 2025 (sau Nghị quyết 1656/NQ-UBTVQH15).
- **Đơn vị giá:** ô giá thô có "x tỷ" / "x triệu" (giá tổng) và "x triệu/m²"; `scripts/d2_prices.py` tự quy đổi về triệu đồng/m² và đối chiếu với tệp đã xử lý (khớp 99,98% trong 1%, xem `results/d2_prices.json`).
- **Tin giá "thỏa thuận"** (2.679 tin, 17,9% tin thô; tỷ lệ khác nhau theo quận, ví dụ Hà Đông 27,9%, Thanh Xuân 10,6%) nằm ở tệp riêng `eng_chungcu_thoathuan.csv`. Các tin này không có biến mục tiêu nên không dùng để huấn luyện hay đánh giá.
- **Thời điểm thu thập:** bộ gốc không ghi thời điểm cho từng tin; nhóm dùng ngày đăng làm trục thời gian. Tin nhập tay có cột `crawled_at`.
- **Bỏ trùng giữa các nguồn:** chỉ có một nguồn (batdongsan.com.vn), nên chỉ bỏ trùng gần đúng trong cùng nguồn. Khóa bỏ trùng không dùng mã tin, nên vẫn áp dụng được khi gộp thêm nguồn khác hoặc tin nhập tay.
- **Dữ liệu cá nhân:** tệp thô có tên người đăng; nhóm **không** dùng cột này, cũng không dùng mô tả tự do. Mã tin chỉ là khóa nối.

## 3. Quá trình thu thập
- Nhóm gốc thu thập từ batdongsan.com.vn năm 2024 (theo kho gốc, dùng trình duyệt tự động).
- **Nhóm 2 không tự thu thập tự động:** đã kiểm tra robots.txt và điều khoản của 10 nguồn (`docs/NGUON_DU_LIEU.md`); các nguồn lớn chặn bot hoặc cấm sao chép. Theo quy định của đề, nhóm dùng bộ dữ liệu đã công bố. Mẫu `data/manual/listings.csv` dùng để nhập tay tin bổ sung (có `crawled_at`, `Nguồn`, `nguon_url`); bộ nạp tự gộp nếu có dòng.

## 4. Tiền xử lý và làm giàu (`src/housing.py`, `scripts/d2_enrich.py`)
1. Nối ngày đăng từ tệp thô theo `Mã tin`.
2. Lọc ngoại lai: diện tích 15–500 m²; giá/m² ngoài phân vị 0,5–99,5%.
3. Bỏ trùng gần đúng: cùng dự án, số phòng ngủ, diện tích làm tròn 1 m², log giá/m² làm tròn 0,01 (≈1%); giữ tin đăng muộn nhất. Bỏ 2.499 tin (≈20,6%), chủ yếu là tin đăng lại.
4. Phường/Xã 2025: bảng ánh xạ của Dorabot ([sap-nhap-2025](https://github.com/Dorabot-io/sap-nhap-2025), CC BY 4.0, commit `9a89430`); tên lệch được sửa bằng bảng bí danh (Mỗ Lao → Mộ Lao, Trung Tự → Phương Liên - Trung Tự, Văn Miếu → Văn Miếu - Quốc Tử Giám). Phường cũ bị chia cho nhiều phường mới: dùng tên phường mới trong địa chỉ OSM của tọa độ dự án; không có thì lấy phường mới đầu tiên trong nghị quyết.
5. Mã hóa địa lý bằng Nominatim theo (dự án, phường, quận), thứ tự dự phòng: dự án + quận → dự án → phường → quận; loại kết quả cách tâm quận > 10 km. Tối đa 1 request/giây, User-Agent riêng, cache `data/external/osm/nominatim_cache.json`.
6. Overpass (một lần): 20 ga đường sắt đô thị đang/sắp vận hành (tuyến 2A; 8 ga trên cao tuyến 3), trường học, công viên trong khung bao Hà Nội. Khoảng cách tính bằng công thức haversine.

Thống kê làm giàu: xem `results/d2_enrich.json`.

## 5. Sử dụng
- **Phù hợp:** học tập, so sánh phương pháp, minh họa diễn giải mô hình.
- **Không phù hợp:** định giá thực tế, cho vay, thẩm định; suy luận về giá giao dịch.
- **Thiên lệch đã biết:** giá rao thường cao hơn giá giao dịch; tin đăng lại; một nguồn duy nhất; dữ liệu 2024 (trước sắp xếp hành chính và trước khi tuyến 3 mở); cờ tiện ích trích từ văn bản tin rao do người bán tự khai.

## 6. Phân phối và giấy phép
- Kho gốc **không có giấy phép** → nhóm không phát hành lại dữ liệu; `data/external/` và `data/processed/` nằm trong `.gitignore`. Tái lập bằng `python scripts/fetch_tn8203.py` rồi `python scripts/d2_enrich.py`.
- Dữ liệu OSM: © OpenStreetMap contributors, ODbL. Bảng ánh xạ hành chính: CC BY 4.0, ghi nguồn Dorabot.

## 7. Bảo trì
Nhóm 2, trong thời gian môn học. Báo lỗi qua issue của kho mã.
