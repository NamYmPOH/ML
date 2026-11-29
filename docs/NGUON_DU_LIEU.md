# Đánh giá nguồn dữ liệu – Đề tài 5 (kiểm tra ngày 29/11/2026)

Yêu cầu của đề: tuân thủ điều khoản sử dụng, robots.txt và giới hạn tần suất; nguồn không cho phép thu thập tự động thì dùng bộ dữ liệu đã công bố và bổ sung thủ công.

## 1. Trang tin rao bất động sản

| Nguồn | robots.txt (`User-agent: *`) | Chặn bot | Điều khoản sử dụng | Kết luận |
|---|---|---|---|---|
| **batdongsan.com.vn** | Cho phép toàn bộ | **Có** – trang Cloudflare "Just a moment…" ngay cả với sitemap.xml | Không đọc được (HTTP 403 cả 3 URL thử) | **Không crawl tự động.** Muốn lấy được phải vượt Cloudflare (như `undetected_chromedriver` của repo TN8203) – trái tinh thần đề. Mở điều khoản bằng trình duyệt để đọc nếu cần trích dẫn. |
| **nhatot.com / chotot.com** | Cho phép trang tin; **cấm** phân trang `?page=`, lọc `?price=`, `?q=`…; chặn hẳn các bot AI | **Có** – Cloudflare trên sitemap | [Điều khoản](https://trogiup.chotot.com/dieu-khoan-su-dung/) mục 2: cấm sao chép, cấm "đưa vào bất kỳ hệ thống truy tìm thông tin nào" trừ mục đích cá nhân; mục 1.2: cấm dùng phần mềm gây tải bất hợp lý, có thể dựng rào cản kỹ thuật | **Không được thu thập tự động.** |
| **homedy.com** | Cho phép (trừ `/*amp*`, `/*-bg*`, `/js/`) | Không | [Quy chế](https://homedy.com/quy-che-hoat-dong) mục IX.1: cấm sao chép, sử dụng, phổ biến bất hợp pháp; mục XI: chỉ dành cho mục đích cá nhân. Không có điều khoản riêng về crawl/bot | **Vùng xám → xin phép bằng văn bản trước.** |
| **mogi.vn** | Cho phép (cấm `/api/`, `/Property/`, `/MarketPrice/`) | Không | [Điều khoản](https://trogiup.mogi.vn/dieu-khoan-su-dung/): cấm dùng cho mục đích thương mại khi chưa có văn bản; thông tin tin rao chỉ dùng cho giao dịch hợp pháp. Phần sau của [quy chế](https://trogiup.mogi.vn/quy-che-hoat-dong/) (mục 10.x: cấm sao chép, cấm dùng để dự báo nhu cầu thị trường) **chưa kiểm chứng nguyên văn** | **Vùng xám → xin phép**; đọc kỹ mục 10 quy chế trước. |
| **alonhadat.com.vn** | Cho phép tin bán (chỉ cấm `can-mua`, `can-thue`, form) | Không; sitemap tải bình thường | Không có trang điều khoản; chân trang ghi bản quyền: sao chép một phần hay toàn bộ khi chưa có đồng ý bằng văn bản là vi phạm | **Vùng xám → xin phép bằng văn bản.** |
| muaban.net, guland.vn, rever.vn, i-batdongsan.com | Cho phép phần lớn | Chưa thử | **Chưa đọc** | Chưa kết luận. |

**Kết luận chung:** không nguồn nào cho phép rõ ràng việc thu thập tự động hay dùng cho nghiên cứu. Hai nguồn lớn nhất (batdongsan, nhatot) có chặn bot hoặc cấm trong điều khoản.

## 2. Phương án dữ liệu đề xuất (theo thứ tự ưu tiên)

1. **Xin phép bằng văn bản** (email) homedy, mogi, alonhadat: nêu rõ mục đích học tập, phi thương mại, tần suất ≤ 1 request/3 giây, không lưu thông tin cá nhân người đăng, không công bố lại dữ liệu thô. Nguồn nào đồng ý thì crawl nguồn đó; lưu email đồng ý vào phụ lục và datasheet.
2. **Bộ dữ liệu đã công bố** làm nền: dữ liệu chung cư Hà Nội 2024 của repo TN8203/Hanoi-Housing-Prices-Prediction (~15.100 tin, đăng 31/01–11/03/2024). Lưu ý: **repo không có file LICENSE** → chỉ dùng cho học tập, trích dẫn rõ, không phát hành lại; tìm thêm bộ dữ liệu trên Kaggle/Hugging Face có giấy phép rõ ràng.
3. **Bổ sung thủ công:** nhóm tự đọc và nhập tin mới (có `crawled_at`) trong 3–4 tuần, đủ để làm tập kiểm tra theo thời gian (tuần cuối).
4. Báo cáo nêu rõ giới hạn: dữ liệu ghép từ nhiều thời điểm, giá rao ≠ giá giao dịch.

## 3. Dịch vụ địa lý (làm giàu dữ liệu)

**Nominatim công cộng** ([chính sách](https://operations.osmfoundation.org/policies/nominatim/)):
- Tối đa **1 request/giây**; chạy liên tục > 1 ngày hoặc theo lịch thì tối đa **4 request/phút**.
- Bắt buộc User-Agent riêng mô tả ứng dụng (không dùng UA mặc định của thư viện).
- Bắt buộc **cache** kết quả; một luồng, một máy.
- Cấm truy vấn hệ thống kiểu quét lưới; phải ghi công OpenStreetMap (ODbL).
- → Geocode theo **dự án/tòa nhà** (vài trăm truy vấn, chạy một lần, có cache), không theo từng tin.

**Overpass API** ([hướng dẫn](https://dev.overpass-api.de/overpass-doc/en/preface/commons.html)): khoảng ≤ 10.000 request/ngày và ≤ 1 GB/ngày; mặc định timeout 180 s, bộ nhớ 512 MiB.
- → Tải **một lần** toàn bộ ga đường sắt đô thị, trường học, công viên trong khung bao Hà Nội, lưu file, tính khoảng cách cục bộ.

## 4. Việc nhóm cần tự làm

- [ ] Gửi email xin phép homedy, mogi, alonhadat (nhóm tự gửi).
- [ ] Mở điều khoản batdongsan.com.vn bằng trình duyệt, đọc và lưu bản chụp để trích dẫn.
- [ ] Đọc toàn văn mục 10 quy chế mogi.vn.
- [ ] Hỏi giảng viên: dùng dữ liệu công bố 2024 + bổ sung thủ công có đạt yêu cầu "≥ 5.000 tin trong ≥ 4 tuần" không.
