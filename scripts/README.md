# Thư mục `scripts/` — Công cụ Vận hành & Đánh giá Hệ thống RAG-Edu

Thư mục này chứa các script dòng lệnh (CLI) độc lập phục vụ toàn bộ vòng đời vận hành, kiểm thử nhanh và chạy thực nghiệm đánh giá hệ thống **RAG-Edu-HUMG**.

> **Lưu ý:** Luôn chạy các lệnh bên dưới từ **thư mục gốc của dự án** (`rag-edu/`) sau khi đã kích hoạt môi trường ảo (`.venv`) và cấu hình biến môi trường trong `.env`.

---

## Tổng quan các script

| Tên tệp | Vai trò chính | Gọi Gemini API |
| :--- | :--- | :---: |
| `build_index.py` | Chạy pipeline nạp dữ liệu, làm sạch, phân mảnh, khử trùng lặp và lập chỉ mục ChromaDB | Embedding |
| `ask.py` | Hỏi đáp tương tác trực tiếp trên terminal (hỗ trợ hội thoại đa lượt & trích dẫn nguồn) | LLM + Embedding |
| `check_quota.py` | Theo dõi mức tiêu thụ quota trong ngày (LLM, Embedding, RPM) và trạng thái API Key | Không |
| `evaluate_rag.py` | Chạy thực nghiệm đánh giá tầng truy xuất & 5 luồng xử lý, tự động xuất bảng và biểu đồ | LLM + Embedding |

---

## Hướng dẫn sử dụng chi tiết

### 1. `build_index.py` — Xây dựng kho tri thức Vector Store
Thực thi pipeline nạp dữ liệu ngoại tuyến (Offline Ingestion) qua 3 bước:
1. Đọc và làm sạch tài liệu từ `data/raw/` (lưu bản text đã xử lý tại `data/processed/`).
2. Chia nhỏ văn bản (chunking) kèm tiền tố định danh và khử trùng lặp (lưu tại `data/chunks/chunks.jsonl`).
3. Tạo vector embedding bằng `GEMINI_EMBEDDING_MODEL` và lưu vào `chroma_db/`.

**Câu lệnh sử dụng:**
```bash
# Xây dựng mới toàn bộ index (mặc định reset dữ liệu cũ trong ChromaDB)
python scripts/build_index.py

# Nạp bổ sung dữ liệu mà không xóa index hiện có
python scripts/build_index.py --no-reset

# Bỏ qua bước khử trùng lặp chunk
python scripts/build_index.py --no-dedup

# Chỉ xem thống kê số lượng document hiện có trong ChromaDB
python scripts/build_index.py --stats
```

---

### 2. `ask.py` — Hỏi đáp tương tác qua Terminal (CLI)
Khởi chạy phiên hỏi đáp trực tiếp trên console thông qua `src/generation/chain.py`, cho phép kiểm tra nhanh luồng định tuyến biểu mẫu, ngữ cảnh hóa câu hỏi nối tiếp và danh sách nguồn trích dẫn (tên tệp, danh mục, tên/mã ngành, sheet hoặc số trang).

**Câu lệnh sử dụng:**
```bash
python scripts/ask.py
```

**Các lệnh điều khiển trong phiên chat:**
* `clear`: Xóa lịch sử hội thoại hiện tại để bắt đầu chủ đề mới.
* `exit` hoặc `quit`: Thoát chương trình.

---

### 3. `check_quota.py` — Kiểm tra hạn mức & trạng thái Gemini API
Đọc dữ liệu từ `data/quota_usage.json` và bộ quản lý xoay vòng key (`src/common/models.py`) để hiển thị tình trạng sử dụng API trong ngày:
* Số lượng API Key đang hoạt động.
* Số lượt gọi đã dùng / còn lại đối với **LLM** và **Embedding**.
* Tốc độ gọi hiện tại (**RPM** — request/phút) và số lần chạm giới hạn `429`.
* Thời gian chờ hồi phục nếu toàn bộ key đang ở trạng thái tạm nghỉ (cooldown).

**Câu lệnh sử dụng:**
```bash
python scripts/check_quota.py
```

---

### 4. `evaluate_rag.py` — Chạy thực nghiệm & Xuất số liệu đánh giá
Thực thi tự động bộ kiểm thử chuẩn (Ground Truth) trên hai khía cạnh:
1. **Đánh giá tầng truy xuất:** So sánh 4 phương pháp (`BM25`, `Dense Vector`, `Hybrid RRF`, `Hybrid + Reranker`) qua các chỉ số `Recall@1`, `Recall@4`, `Recall@5`, `MRR@5` và độ trễ trung bình.
2. **Đánh giá 5 luồng xử lý đầu cuối:** Đo độ trễ, chi phí lượt gọi LLM / truy vấn ChromaDB và tỷ lệ chính xác trên 5 kịch bản (Chào hỏi & lọc nhiễu, Tra cứu biểu mẫu, Câu hỏi ngoài phạm vi, Single-turn RAG, Multi-turn RAG).

**Câu lệnh sử dụng:**
```bash
# Chạy toàn bộ thực nghiệm (cả truy xuất và 5 luồng xử lý)
python scripts/evaluate_rag.py

# Chỉ chạy thực nghiệm tầng truy xuất (tiết kiệm quota LLM)
python scripts/evaluate_rag.py --retrieval-only

# Tùy chỉnh độ trễ nghỉ giữa các request (giây), top-k đánh giá và thư mục xuất kết quả
python scripts/evaluate_rag.py --eval-k 5 --rpm-sleep 1.0 --output-dir results/chapter4
```

**Tệp kết quả đầu ra (mặc định tại `results/chapter4/`):**
* `bang_4_2_retrieval.csv` / `.md`: Bảng so sánh hiệu năng các phương pháp truy xuất.
* `bang_4_3_flows.csv` / `.md`: Bảng đánh giá hiệu năng và chi phí API trên 5 luồng xử lý.
* `hinh_4_1_retrieval_comparison.png`: Biểu đồ cột so sánh `Recall@1`, `Recall@5`, `MRR@5` (300 DPI).
* `hinh_4_2_flow_latency_cost.png`: Biểu đồ so sánh độ trễ và số lượt gọi API theo luồng (300 DPI).
* `detailed_eval_logs.json`: Nhật ký chi tiết kết quả từng mẫu thử phục vụ đối chiếu và phân tích lỗi.