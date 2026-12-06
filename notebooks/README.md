Dưới đây là nội dung hoàn chỉnh cho tệp `notebooks/README.md`, mô tả rõ cấu trúc thư mục, chức năng của từng workflow tự động hóa trên n8n cũng như hướng dẫn sử dụng notebook thử nghiệm trong dự án **RAG-Edu**.

Bạn chỉ cần sao chép toàn bộ nội dung Markdown dưới đây và dán trực tiếp vào tệp `README.md`:

```markdown
# Notebooks & Tự động hóa Thu thập Dữ liệu (n8n Workflows)

Thư mục này lưu trữ các kịch bản tự động hóa thu thập dữ liệu (data scraping/automation) bằng **n8n** và Jupyter Notebook phục vụ việc khám phá dữ liệu, thử nghiệm tham số cho hệ thống **RAG-Edu (HUMG)**.

## Cấu trúc thư mục

```text
notebooks/
├── jsonfile_auto_workflow_n8n/
│   ├── Cao_du_lieu_chuan_dau_ra.json          # Workflow cào toàn bộ tài liệu Chuẩn đầu ra (PDF)
│   ├── cao_du_lieu_ve_cac_chuong_trinh.json   # Workflow cào thông tin 52+ ngành & 5 Tab CTĐT ra Excel
│   └── HUMG_RAG_auto_rename_drive_file.json   # Workflow chuẩn hóa tên file & đồng bộ link Google Drive
├── 01_explore.ipynb                           # Notebook thử nghiệm chunking, Hybrid Search & RAG
└── README.md                                  # Tài liệu hướng dẫn thư mục

```

---

## 1. Chi tiết các Workflow n8n (`jsonfile_auto_workflow_n8n/`)

Các tệp `.json` trong thư mục này là bản xuất (export) của các luồng tự động hóa trên **n8n**, dùng để thu thập và chuẩn hóa dữ liệu đầu vào trước khi đưa vào `data/raw/`:

| Tên tệp Workflow | Chức năng chính | Đầu ra tương ứng trong dự án |
| --- | --- | --- |
| **`Cao_du_lieu_chuan_dau_ra.json`** | Quét danh sách các văn bản chuẩn đầu ra trên cổng thông tin HUMG, tải file PDF gốc hàng loạt (có độ trễ chống chặn IP) và đẩy lên Google Drive. | Thư mục `data/raw/chuan_dau_ra/` |
| **`cao_du_lieu_ve_cac_chuong_trinh.json`** | Bóc tách payload Next.js từ trang Chương trình đào tạo HUMG để thu thập thông tin chi tiết toàn bộ các ngành (mã ngành, chỉ tiêu, tổ hợp môn, học phí và nội dung 5 Tab). | Tệp `data/raw/chuong_trinh/Tat_ca_nganh_HUMG_Full.xlsx` |
| **`HUMG_RAG_auto_rename_drive_file.json`** | Tự động chuẩn hóa tên tệp biểu mẫu/tài liệu trên Google Drive và xuất danh sách ánh xạ tên file – đường dẫn tải trực tiếp phục vụ luồng tra cứu ngoài RAG (`form_finder.py`). | Tệp `data/raw/drives_link/drive_links.csv` |

### Hướng dẫn nạp lại Workflow vào n8n

1. Mở giao diện làm việc của **n8n** và tạo một Workflow mới.
2. Chọn biểu tượng **Menu (`...`)** ở góc trên bên phải $\rightarrow$ chọn **Import from File...** (hoặc mở tệp `.json`, copy toàn bộ nội dung và nhấn `Ctrl + V` trực tiếp lên canvas).
3. Cập nhật lại thông tin xác thực (**Credentials**) cho các node **Google Drive** và **Google Sheets** theo tài khoản của bạn trước khi nhấn **Execute Workflow**.

---

## 2. Notebook thử nghiệm (`01_explore.ipynb`)

Notebook dùng để kiểm tra và tinh chỉnh các thành phần trong pipeline mà không làm ảnh hưởng đến dữ liệu sản phẩm:

* **Khảo sát Chunking:** So sánh số lượng mảnh văn bản sau bước tách cấu trúc (`splitter.py`) và khử trùng lặp SHA-256 / Jaccard (`dedup.py`) với các mức `chunk_size` (600, 900, 1200).
* **Kiểm thử Truy xuất Lai (Hybrid Search):** Đánh giá kết quả kết hợp giữa Vector Search (ChromaDB) và BM25 (RRF + Reranker) trên các truy vấn quy chế và mã ngành/tổ hợp môn.
* **Kiểm thử Định tuyến Biểu mẫu (`Form Router`):** Xác minh khả năng trả link biểu mẫu từ `drive_links.csv` với độ trễ thấp mà không tiêu tốn quota LLM.
* **Hội thoại nhiều lượt:** Kiểm tra bước viết lại câu hỏi độc lập (`contextualize_question`) khi có lịch sử trò chuyện.

### Yêu cầu khi chạy Notebook

* Kích hoạt môi trường ảo `.venv` của dự án và đảm bảo tệp `.env` ở thư mục gốc đã khai báo `GOOGLE_API_KEY`.
* Luôn giữ tham số `save_processed=False` và `save_chunks=False` khi thử nghiệm trong notebook để tránh ghi đè dữ liệu đã lập chỉ mục.

```

```