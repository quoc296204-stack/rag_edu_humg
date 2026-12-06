

# Hệ thống Hỏi đáp Giáo dục & Đào tạo (RAG-Edu)

Hệ thống hỏi đáp tự động dựa trên kiến trúc **RAG (Retrieval-Augmented Generation)** hỗ trợ tra cứu thông tin về chuẩn đầu ra, chương trình đào tạo, quy chế và biểu mẫu học vụ sử dụng mô hình **Google Gemini** và cơ sở dữ liệu vector **ChromaDB**.

---

## 1. Cấu trúc thư mục dự án

```
rag-edu/
├── .env                          # Biến môi trường thực tế (không đẩy lên Git)
├── .env.example                  # File mẫu cấu hình biến môi trường
├── .gitignore                    # Bỏ qua .env, .venv/, chroma_db/, data/quota_usage.json
├── requirements.txt              # Danh sách thư viện Python cần thiết
├── README.md                     # Tài liệu hướng dẫn sử dụng & giới thiệu dự án
├── config.py                     # Cấu hình chung (chunk size, top-k, model...)
│
├── assets/                       # Tài nguyên tĩnh (ảnh chụp giao diện, logo cho README)
│
├── data/
│   ├── quota_usage.json          # Bộ đếm lượt gọi API & RPM trong ngày (tự sinh, không đẩy Git)
│   ├── raw/                      # Dữ liệu gốc (pdf, docx, xlsx, txt, md)
│   │   ├── chuan_dau_ra/         # Tài liệu chuẩn đầu ra các ngành -> Đưa vào RAG
│   │   ├── chuong_trinh/         # Dữ liệu chương trình đào tạo (.xlsx) -> Đưa vào RAG
│   │   ├── quy_che/              # Văn bản quy chế đào tạo, học bổng -> Đưa vào RAG
│   │   ├── bieu_mau/             # File gốc biểu mẫu (không nhúng vector)
│   │   └── drives_link/
│   │       └── drive_links.csv   # Chứa tên file biểu mẫu và URL Google Drive (xử lý ngoài RAG)
│   ├── processed/                # Dữ liệu văn bản sạch sau loader + cleaner
│   │   ├── manifest.json
│   │   ├── chuan_dau_ra/
│   │   ├── chuong_trinh/
│   │   └── quy_che/
│   └── chunks/                   # Dữ liệu sau khi chia nhỏ và khử trùng lặp
│       ├── chunks.jsonl
│       └── split_stats.json
│
├── chroma_db/                    # Vector store (tự động sinh ra khi chạy build_index)
│
├── src/
│   ├── __init__.py
│   ├── common/
│   │   ├── __init__.py
│   │   ├── models.py             # Khởi tạo get_embeddings(), get_llm() & xoay vòng API Key
│   │   └── quota_tracker.py      # Theo dõi lượt gọi API LLM/Embedding & RPM trong ngày
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── loader.py             # Đọc PDF, DOCX (giữ bảng), Excel (tách từng ngành)
│   │   ├── cleaner.py            # Chuẩn hóa Unicode NFC, nối dòng gãy, lọc nhiễu
│   │   ├── splitter.py           # Chia chunk theo cấu trúc Điều/Chương/Tab + gắn tiền tố định danh
│   │   ├── dedup.py              # Khử trùng lặp tuyệt đối (SHA-256) & gần đúng (Jaccard)
│   │   └── indexer.py            # Tạo Embedding theo batch và lưu vào ChromaDB
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── form_finder.py        # Tra cứu nhanh link biểu mẫu ngoài luồng RAG
│   │   └── retriever.py          # Lọc Metadata -> Hybrid Search (Vector + BM25 RRF) -> Reranker
│   └── generation/
│       ├── __init__.py
│       ├── prompts.py            # Định nghĩa CONDENSE_QUESTION_PROMPT & RAG_PROMPT
│       └── chain.py              # Điều phối luồng: Form Router -> Contextualize -> Retrieve -> Generate
│
├── app/
│   ├── __init__.py
│   └── streamlit_app.py          # Giao diện hỏi đáp học vụ, bộ lọc tài liệu, biểu mẫu & quota
│
├── scripts/
│   ├── __init__.py
│   ├── build_index.py            # Chạy pipeline nạp dữ liệu từ data/raw -> chroma_db
│   ├── ask.py                    # Hỏi đáp trực tiếp qua terminal (dùng để test nhanh)
│   └── check_quota.py            # Kiểm tra thống kê quota Gemini API trên terminal
│
├── tests/
│   └── test_pipeline.py          # Kiểm thử unit test toàn bộ luồng xử lý
│
└── notebooks/                    # Thu thập dữ liệu tự động & thử nghiệm tham số
    ├── jsonfile_auto_workflow_n8n/
    │   ├── Cao_du_lieu_chuan_dau_ra.json         # Workflow n8n cào dữ liệu chuẩn đầu ra
    │   ├── cao_du_lieu_ve_cac_chuong_trinh.json  # Workflow n8n cào thông tin chương trình đào tạo
    │   └── HUMG_RAG_auto_rename_drive_file.json  # Workflow n8n tự động đổi tên file trên Google Drive
    ├── crawl_data.ipynb          # Notebook thu thập, trích xuất và làm sạch dữ liệu thô
    └── README.md                 # Tài liệu hướng dẫn quy trình cào dữ liệu & cấu hình n8n
```

---

## 2. Tải mã nguồn & Cập nhật dự án (Git)

### Lần đầu tải dự án về máy:

```bash
git clone <URL_REPOSITORY_CỦA_BẠN>
cd rag-edu

```

### Cập nhật code mới nhất từ nhóm (khi có thay đổi):

```bash
git pull origin main

```

*(Lưu ý: Nếu nhánh chính của repo là `master`, thay `main` bằng `master`).*

---

## 3. Cài đặt môi trường & Cấu hình

### Bước 1: Tạo và kích hoạt môi trường ảo (Virtual Environment)

```bash
python -m venv .venv

# Đối với Windows:
.venv\Scripts\activate

# Đối với Linux / macOS:
source .venv/bin/activate

```

### Bước 2: Cài đặt các thư viện phụ thuộc

```bash
pip install -r requirements.txt

```

### Bước 3: Lấy API Key và cấu hình file `.env`

1. Truy cập [Google AI Studio](https://aistudio.google.com/) và tạo một **API Key**.
2. Tạo file `.env` tại thư mục gốc của dự án (có thể copy từ `.env.example`):
```bash
# Windows (Command Prompt)
copy .env.example .env

# Linux / macOS / Git Bash
cp .env.example .env

```


3. Mở file `.env` và điền thông tin cấu hình theo mẫu sau:
```env
GOOGLE_API_KEY=dien_api_key_cua_ban_vao_day
GEMINI_LLM_MODEL=gemini-3.5-flash
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001

```



---

## 4. Hướng dẫn chạy dự án

Đảm bảo bạn đã kích hoạt môi trường ảo (`.venv`) và đang đứng ở thư mục gốc dự án trước khi chạy các lệnh dưới đây.

### Bước 1: Tiền xử lý và trích xuất dữ liệu tài liệu

*(Chỉ cần chạy lại khi có thêm hoặc sửa đổi tài liệu trong thư mục `data/`)*

```bash
python -c "import json; from pathlib import Path; from src.ingestion.loader import load_all_documents; docs = load_all_documents(); out = Path('data/processed/forms_enriched.json'); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps([{'content': d.page_content, 'metadata': d.metadata} for d in docs], ensure_ascii=False, indent=2), encoding='utf-8'); print('Xong:', len(docs), 'docs')"

```

### Bước 2: Tạo Embedding và lưu vào ChromaDB

*(Chỉ cần chạy 1 lần duy nhất để khởi tạo thư mục `chroma_db/`, hoặc chạy lại khi cập nhật dữ liệu mới)*

```bash
python scripts/build_index.py

```

### Bước 3: Chạy hệ thống hỏi đáp

Bạn có thể chọn một trong hai cách sau để sử dụng hệ thống:

* **Cách 1: Chạy giao diện Web (Khuyên dùng)**
```bash
streamlit run app/streamlit_app.py

```


Sau khi chạy lệnh, trình duyệt sẽ tự động mở giao diện chat tại địa chỉ `http://localhost:8501`.
* **Cách 2: Hỏi đáp trực tiếp trên Terminal (Test nhanh)**
```bash
python scripts/ask.py

```



---

## 5. Lưu ý khi vận hành

* **Không cần chạy lại Bước 1 và Bước 2** trong những lần mở ứng dụng tiếp theo nếu dữ liệu gốc không thay đổi; hệ thống sẽ tự động đọc vector đã lưu trong `chroma_db/`.
* Tuyệt đối không đẩy file `.env` chứa `GOOGLE_API_KEY` cá nhân lên GitHub.

## 6. Giao diện & Tính năng chính

![Giao diện hỏi đáp RAG-Edu-HUMG](assets/ui_chat.png)

- **Hỏi đáp học vụ thông minh:** Tra cứu quy chế đào tạo, chuẩn đầu ra và thông tin tuyển sinh các ngành kèm trích dẫn nguồn tài liệu.
- **Bộ lọc truy xuất theo danh mục & tệp:** Thu hẹp phạm vi tìm kiếm theo từng nhóm tài liệu hoặc văn bản cụ thể.
- **Tra cứu nhanh biểu mẫu:** Tìm kiếm và mở trực tiếp link tải các biểu mẫu hành chính của nhà trường.