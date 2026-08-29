# Thảo luận định hướng: Hỗ trợ dịch thuật Song miền (Fiction & Nonfiction)

Tài liệu này ghi lại các ý tưởng thảo luận chính để chuẩn bị mở rộng Babel từ một công cụ chuyên dịch tiểu thuyết sang hỗ trợ thêm sách phi hư cấu (khảo cứu, khoa học xã hội, tiểu luận).

---

## 1. Vấn đề quan sát được

Codebase hiện tại (`wenyi` / `babel`) được thiết kế và tối ưu hoàn toàn cho tiểu thuyết (đặc biệt là web novel và light novel):

- **Giọng điệu dịch:** Prompt mặc định yêu cầu mô hình đóng vai dịch giả văn học, chú trọng nhịp điệu hội thoại, cảm xúc nhân vật và đại từ xưng hô.
- **Phân tích mở đầu:** Bộ phân tích (Analyzer) tập trung quét danh sách nhân vật, giới tính, quan hệ và thói quen nói chuyện (khẩu đầu thiền).
- **Tóm tắt ngữ cảnh:** Quá trình quét trước (Prescan) tóm tắt diễn biến cốt truyện, cao trào và các nút thắt câu chuyện.
- **Thuật ngữ:** Mô hình thuật ngữ ưu tiên tên người, danh xưng, xưng hô tôn kính và câu cửa miệng.
- **Thẩm định & Sửa lỗi:** Bộ kiểm tra giả định văn bản có hội thoại và kiểm tra nghiêm ngặt số lượng dấu ngoặc kép.

Khi đưa sách phi hư cấu (triết học, chuyên khảo, tài liệu học thuật) vào dịch, các giả định trên dẫn đến giọng văn quá kịch tính, thiếu tính chính xác về khái niệm và bỏ sót các thuật ngữ chuyên ngành.

---

## 2. Ý tưởng cốt lõi: Tách biệt Lõi bất biến và Cấu hình miền

Thay vì viết lại toàn bộ hệ thống hoặc fork thành hai dự án riêng, giải pháp hợp lý là chia hệ thống làm hai phần:

### A. Lõi bất biến (Invariant Engine)
Những phần xử lý kỹ thuật chung không phụ thuộc vào thể loại sách:
- Đọc và phân giải cấu trúc file (EPUB, PDF, TXT, HTML, Markdown).
- Phân đoạn văn bản thành các batch nhỏ và cơ chế điền ngược 1:1 bảo toàn định dạng.
- Quản lý trạng thái bằng SQLite và checkpoint sau từng batch.
- Cơ chế resume (dừng và tiếp tục bất kỳ lúc nào mà không dịch lại từ đầu).
- Kết nối đa nhà cung cấp LLM và theo dõi token.
- Đóng gói file EPUB đầu ra (giữ nguyên CSS, ảnh, mục lục, liên kết).

### B. Cấu hình miền có thể thay thế (Pluggable Profiles)
Những phần điều chỉnh linh hoạt tùy theo loại sách đang dịch:

1. **Miền Tiểu thuyết (Fiction Profile):**
   - Tập trung vào tính cách nhân vật, đại từ xưng hô linh hoạt, giữ nhịp đối thoại tự nhiên.
   - Trích xuất: Tên nhân vật, biệt danh, quan hệ, thói quen xưng hô.
   - Tóm tắt: Diễn biến tình tiết, xung đột, bước ngoặt.

2. **Miền Phi hư cấu (Nonfiction Profile):**
   - Tập trung vào tính nhất quán của khái niệm, giọng văn học thuật khách quan, câu cú rõ ràng.
   - Trích xuất: Khái niệm cốt lõi, thuật ngữ chuyên môn, tên riêng lịch sử, tên tổ chức, tên tác phẩm trích dẫn.
   - Tóm tắt: Luận điểm chính, phương pháp luận, chuỗi lập luận logic qua từng chương.

---

## 3. Các câu hỏi thảo luận cho phiên làm việc tiếp theo

Khi bước vào giai đoạn thiết kế và triển khai cụ thể, cần thảo luận thêm một số điểm:

1. **Cơ chế chọn chế độ:**
   - Nên để người dùng cấu hình thủ công qua `config.yaml` / CLI flag (`--mode fiction|nonfiction`) hay cho phép hệ thống tự động phân loại dựa trên vài chương đầu?

2. **Xử lý các thể loại lai (Hybrid):**
   - Các tác phẩm như hồi ký, tiểu sử, lịch sử kể chuyện (narrative nonfiction) sẽ áp dụng quy tắc nào để vừa có sự mạch lạc về thuật ngữ vừa giữ được giọng văn lôi cuốn?

3. **Xử lý chú thích và trích dẫn:**
   - Sách học thuật thường có hệ thống chú thích cuối trang (footnotes) và danh mục tài liệu tham khảo dày đặc. Cần cách xử lý riêng để không làm xáo trộn ngữ cảnh dịch chính văn.

4. **Kế hoạch thực hiện:**
   - Nên làm theo từng bước nhỏ: bắt đầu từ việc tách prompt trong `agents/prompts.py`, sau đó mới mở rộng dần sang bộ phân tích (`analyzer.py`) và thuật ngữ (`glossary/`).
