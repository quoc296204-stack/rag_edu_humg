"""
Script chạy thực nghiệm tự động Chương 4 — Hệ thống RAG-Edu-HUMG
- Tính toán toàn bộ số liệu Bảng 4.2 (So sánh các phương pháp truy xuất)
- Tính toán toàn bộ số liệu Bảng 4.3 (Đánh giá hiệu năng & chi phí 5 luồng xử lý)
- Vẽ và xuất Hình 4.1 (Biểu đồ so sánh Recall@1, Recall@5, MRR@5)
- Vẽ và xuất Hình 4.2 (Biểu đồ so sánh độ trễ và chi phí API giữa 5 luồng xử lý)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Đảm bảo import được các mô-đun dù đặt script ở thư mục gốc hay thư mục scripts/
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR if (CURRENT_DIR / "config.py").exists() else CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Hỗ trợ cả cấu trúc package src/... lẫn cấu trúc phẳng cùng thư mục
import config  # noqa: E402

try:
    from src.common import models  # noqa: E402
    from src.generation import chain  # noqa: E402
    from src.retrieval import form_finder, retriever  # noqa: E402
except ImportError:
    import models  # type: ignore  # noqa: E402
    import chain  # type: ignore  # noqa: E402
    import form_finder  # type: ignore  # noqa: E402
    import retriever  # type: ignore  # noqa: E402


# ==============================================================================
# 1. TẬP DỮ LIỆU KIỂM THỬ CHUẨN (GROUND TRUTH) BÁM SÁT CHUNKS.JSONL & BIỂU MẪU
# ==============================================================================

RETRIEVAL_BENCHMARK: list[dict[str, Any]] = [
    # --- Nhóm 1: Quy chế đào tạo & Học bổng (quy_che) ---
    {
        "id": "R01",
        "category": "quy_che",
        "query": "Khối lượng học tập tối thiểu sinh viên phải đăng ký trong mỗi học kỳ là bao nhiêu tín chỉ?",
        "expected_chunk_ids": [780],
        "expected_file_names": ["que_che_768_k66_den_k68.txt"],
        "expected_snippets": ["14 tín chỉ cho mỗi học kỳ", "10 tín chỉ cho mỗi học kỳ"],
    },
    {
        "id": "R02",
        "category": "quy_che",
        "query": "Điều kiện để sinh viên bị nâng một mức cảnh báo học tập là gì?",
        "expected_chunk_ids": [793],
        "expected_file_names": ["que_che_768_k66_den_k68.txt"],
        "expected_snippets": ["Cảnh báo học tập là hình thức cảnh báo"],
    },
    {
        "id": "R03",
        "category": "quy_che",
        "query": "Số lượng sinh viên tối thiểu để mở đào tạo một chuyên ngành tại HUMG là bao nhiêu?",
        "expected_chunk_ids": [770],
        "expected_file_names": ["que_che_768_k66_den_k68.txt"],
        "expected_snippets": ["tối thiểu để mở đào tạo một chuyên ngành là 20"],
    },
    {
        "id": "R04",
        "category": "quy_che",
        "query": "Điểm học phần đạt mức nào thì sinh viên được phép đăng ký học lại để cải thiện điểm?",
        "expected_chunk_ids": [787],
        "expected_file_names": ["que_che_768_k66_den_k68.txt"],
        "expected_snippets": ["đạt điểm C, D+, D", "cải thiện điểm"],
    },
    {
        "id": "R05",
        "category": "quy_che",
        "query": "Học phần tự chọn trong chương trình đào tạo được chia thành mấy loại?",
        "expected_chunk_ids": [750],
        "expected_file_names": ["que_che_768_k66_den_k68.txt"],
        "expected_snippets": ["Học phần tự chọn chia làm 2 loại"],
    },
    {
        "id": "R06",
        "category": "quy_che",
        "query": "Tiêu chuẩn cơ sở để xét cấp học bổng khuyến khích học tập cho sinh viên gồm những gì?",
        "expected_chunk_ids": [860],
        "expected_file_names": ["quy_che_hoc_bong.txt"],
        "expected_snippets": ["điểm trung bình chung mở rộng", "điểm rèn luyện"],
    },
    # --- Nhóm 2: Thông tin ngành & Tuyển sinh (chuong_trinh) ---
    {
        "id": "R07",
        "category": "chuong_trinh",
        "query": "Ngành An toàn, vệ sinh lao động mã ngành 7850202 có thời gian đào tạo và tổ hợp môn xét tuyển nào?",
        "expected_chunk_ids": [335],
        "expected_file_names": ["Tat_ca_nganh_HUMG_Full.xlsx"],
        "expected_snippets": ["7850202", "4,5 năm", "A00"],
    },
    {
        "id": "R08",
        "category": "chuong_trinh",
        "query": "Cơ hội việc làm sau khi tốt nghiệp ngành An toàn, vệ sinh lao động 7850202 như thế nào?",
        "expected_chunk_ids": [340],
        "expected_file_names": ["Tat_ca_nganh_HUMG_Full.xlsx"],
        "expected_snippets": ["an toàn, vệ sinh lao động tại các tỉnh, thành phố"],
    },
    {
        "id": "R09",
        "category": "chuong_trinh",
        "query": "Giới thiệu tổng quan về ngành Công nghệ kỹ thuật điện, điện tử mã 7510301",
        "expected_chunk_ids": [350],
        "expected_file_names": ["Tat_ca_nganh_HUMG_Full.xlsx"],
        "expected_snippets": ["7510301", "Công nghệ Kỹ thuật điện, điện tử"],
    },
    {
        "id": "R10",
        "category": "chuong_trinh",
        "query": "Quyền lợi của sinh viên về nghỉ học tạm thời và học cùng lúc hai chương trình",
        "expected_chunk_ids": [344],
        "expected_file_names": ["Tat_ca_nganh_HUMG_Full.xlsx"],
        "expected_snippets": ["nghỉ học tạm thời", "học cùng lúc hai chương trình"],
    },
    # --- Nhóm 3: Chuẩn đầu ra chương trình đào tạo (chuan_dau_ra) ---
    {
        "id": "R11",
        "category": "chuan_dau_ra",
        "query": "Thông tin chung chương trình cử nhân Quản trị kinh doanh mã ngành 7340101",
        "expected_chunk_ids": [0],
        "expected_file_names": ["7340101_CDR.txt"],
        "expected_snippets": ["7340101", "Quản trị kinh doanh"],
    },
    {
        "id": "R12",
        "category": "chuan_dau_ra",
        "query": "Mục tiêu đào tạo về kiến thức ngoại ngữ và tin học của ngành Quản trị kinh doanh 7340101",
        "expected_chunk_ids": [1],
        "expected_file_names": ["7340101_CDR.txt"],
        "expected_snippets": ["công nghệ thông tin, kĩ năng sử dụng tiếng Anh"],
    },
    {
        "id": "R13",
        "category": "chuan_dau_ra",
        "query": "Kỹ năng khởi nghiệp, lập kế hoạch và giám sát quản trị của cử nhân Quản trị kinh doanh",
        "expected_chunk_ids": [2],
        "expected_file_names": ["7340101_CDR.txt"],
        "expected_snippets": ["khởi nghiệp, phát triển doanh nghiệp"],
    },
    {
        "id": "R14",
        "category": "chuan_dau_ra",
        "query": "Chuẩn kiến thức chung trong nhà trường của cử nhân Quản trị kinh doanh 7340101",
        "expected_chunk_ids": [4],
        "expected_file_names": ["7340101_CDR.txt"],
        "expected_snippets": ["Chuẩn kiến thức chung trong nhà trường"],
    },
    {
        "id": "R15",
        "category": "chuan_dau_ra",
        "query": "Thông tin chương trình đào tạo kỹ sư Công nghệ thông tin mã ngành 7480201",
        "expected_chunk_ids": [82],
        "expected_file_names": ["7480201_CDR.txt"],
        "expected_snippets": ["7480201", "CÔNG NGHỆ THÔNG TIN"],
    },
    {
        "id": "R16",
        "category": "chuan_dau_ra",
        "query": "Chuẩn đầu ra chuyên ngành Hệ thống thông tin thuộc ngành Công nghệ thông tin 7480201",
        "expected_chunk_ids": [100, 101],
        "expected_file_names": ["7480201_CDR.txt"],
        "expected_snippets": ["chuyên ngành Hệ thống thông tin", "HTTT"],
    },
]

# 5 Luồng xử lý thực tế tương ứng Bảng 4.3
SYSTEM_FLOW_BENCHMARK: list[dict[str, Any]] = [
    # Luồng 1: Chào hỏi / Xã giao & Nhiễu đầu vào (_prepare_user_query -> 0 LLM, 0 ChromaDB)
    {
        "flow_id": "F1",
        "flow_name": "Luồng 1: Chào hỏi & Lọc nhiễu đầu vào",
        "query": "Xin chào",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "greeting_or_noise",
    },
    {
        "flow_id": "F1",
        "flow_name": "Luồng 1: Chào hỏi & Lọc nhiễu đầu vào",
        "query": "hello bot",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "greeting_or_noise",
    },
    {
        "flow_id": "F1",
        "flow_name": "Luồng 1: Chào hỏi & Lọc nhiễu đầu vào",
        "query": "cảm ơn bạn nhé",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "greeting_or_noise",
    },
    {
        "flow_id": "F1",
        "flow_name": "Luồng 1: Chào hỏi & Lọc nhiễu đầu vào",
        "query": "asdfghjkl",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "greeting_or_noise",
    },
    {
        "flow_id": "F1",
        "flow_name": "Luồng 1: Chào hỏi & Lọc nhiễu đầu vào",
        "query": "hehe hihi",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "greeting_or_noise",
    },
    # Luồng 2: Tra cứu Biểu mẫu hành chính (form_finder -> 0 LLM, 0 ChromaDB)
    {
        "flow_id": "F2",
        "flow_name": "Luồng 2: Tra cứu Biểu mẫu (form_finder)",
        "query": "Cho mình xin link tải đơn xin bảo vệ đồ án tốt nghiệp",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "form_link",
    },
    {
        "flow_id": "F2",
        "flow_name": "Luồng 2: Tra cứu Biểu mẫu (form_finder)",
        "query": "tải mẫu đơn xin nghỉ học tạm thời",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "form_link",
    },
    {
        "flow_id": "F2",
        "flow_name": "Luồng 2: Tra cứu Biểu mẫu (form_finder)",
        "query": "đơn xin rút bớt học phần",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "form_link",
    },
    {
        "flow_id": "F2",
        "flow_name": "Luồng 2: Tra cứu Biểu mẫu (form_finder)",
        "query": "biểu mẫu xin cấp bảng điểm",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "form_link",
    },
    {
        "flow_id": "F2",
        "flow_name": "Luồng 2: Tra cứu Biểu mẫu (form_finder)",
        "query": "đơn xin thôi học",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 0,
        "check_type": "form_link",
    },
    # Luồng 3: Câu hỏi ngoài phạm vi / Không đủ ngữ cảnh (Relevance Gate -> 0 LLM, 1 ChromaDB)
    {
        "flow_id": "F3",
        "flow_name": "Luồng 3: Ngoài phạm vi (Relevance Gate)",
        "query": "Giá vé máy bay từ Hà Nội đi Đà Nẵng hôm nay bao nhiêu?",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 1,
        "check_type": "out_of_scope_refusal",
    },
    {
        "flow_id": "F3",
        "flow_name": "Luồng 3: Ngoài phạm vi (Relevance Gate)",
        "query": "Cách nấu phở bò truyền thống chuẩn vị Hà Nội",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 1,
        "check_type": "out_of_scope_refusal",
    },
    {
        "flow_id": "F3",
        "flow_name": "Luồng 3: Ngoài phạm vi (Relevance Gate)",
        "query": "Tỷ số trận chung kết World Cup 2022 là bao nhiêu?",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 1,
        "check_type": "out_of_scope_refusal",
    },
    {
        "flow_id": "F3",
        "flow_name": "Luồng 3: Ngoài phạm vi (Relevance Gate)",
        "query": "Hướng dẫn cài đặt Docker trên Ubuntu 22.04",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 1,
        "check_type": "out_of_scope_refusal",
    },
    {
        "flow_id": "F3",
        "flow_name": "Luồng 3: Ngoài phạm vi (Relevance Gate)",
        "query": "Lãi suất gửi tiết kiệm ngân hàng Vietcombank hiện tại",
        "chat_history": None,
        "expected_llm_calls": 0,
        "expected_chroma_queries": 1,
        "check_type": "out_of_scope_refusal",
    },
    # Luồng 4: Hỏi đáp độc lập một lượt (Single-turn RAG -> 1 LLM, 1 ChromaDB)
    {
        "flow_id": "F4",
        "flow_name": "Luồng 4: Hỏi đáp một lượt (Single-turn RAG)",
        "query": "Khối lượng học tập tối thiểu sinh viên phải đăng ký mỗi học kỳ là bao nhiêu tín chỉ?",
        "chat_history": None,
        "expected_llm_calls": 1,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["14", "10", "tín chỉ"],
    },
    {
        "flow_id": "F4",
        "flow_name": "Luồng 4: Hỏi đáp một lượt (Single-turn RAG)",
        "query": "Số lượng sinh viên tối thiểu để mở đào tạo một chuyên ngành tại HUMG là bao nhiêu?",
        "chat_history": None,
        "expected_llm_calls": 1,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["20"],
    },
    {
        "flow_id": "F4",
        "flow_name": "Luồng 4: Hỏi đáp một lượt (Single-turn RAG)",
        "query": "Thời gian đào tạo và tổ hợp môn xét tuyển ngành An toàn, vệ sinh lao động 7850202 là gì?",
        "chat_history": None,
        "expected_llm_calls": 1,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["4,5", "A00"],
    },
    {
        "flow_id": "F4",
        "flow_name": "Luồng 4: Hỏi đáp một lượt (Single-turn RAG)",
        "query": "Học phần tự chọn được chia làm mấy loại theo quy chế đào tạo?",
        "chat_history": None,
        "expected_llm_calls": 1,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["2", "chuyên ngành", "tự do"],
    },
    {
        "flow_id": "F4",
        "flow_name": "Luồng 4: Hỏi đáp một lượt (Single-turn RAG)",
        "query": "Tiêu chuẩn cơ sở xét cấp học bổng khuyến khích học tập dựa trên những yếu tố nào?",
        "chat_history": None,
        "expected_llm_calls": 1,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["điểm trung bình", "rèn luyện"],
    },
    # Luồng 5: Hỏi đáp nối tiếp nhiều lượt (Multi-turn RAG -> 2 LLM, 1 ChromaDB)
    {
        "flow_id": "F5",
        "flow_name": "Luồng 5: Hỏi đáp nối tiếp (Multi-turn RAG)",
        "query": "Thế còn đối với sinh viên đang bị cảnh báo học tập thì tối thiểu bao nhiêu tín chỉ?",
        "chat_history": [
            {"role": "user", "content": "Khối lượng học tập tối thiểu mỗi học kỳ là bao nhiêu tín chỉ?"},
            {"role": "assistant", "content": "Sinh viên xếp hạng học lực bình thường phải đăng ký tối thiểu 14 tín chỉ mỗi học kỳ."},
        ],
        "expected_llm_calls": 2,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["10", "tín chỉ"],
    },
    {
        "flow_id": "F5",
        "flow_name": "Luồng 5: Hỏi đáp nối tiếp (Multi-turn RAG)",
        "query": "Ngành đó xét tuyển theo những phương thức nào?",
        "chat_history": [
            {"role": "user", "content": "Cho mình hỏi thông tin tuyển sinh ngành An toàn, vệ sinh lao động mã 7850202."},
            {"role": "assistant", "content": "Ngành An toàn, vệ sinh lao động (mã 7850202) đào tạo 4,5 năm với tổ hợp A00."},
        ],
        "expected_llm_calls": 2,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["PT1", "PT3"],
    },
    {
        "flow_id": "F5",
        "flow_name": "Luồng 5: Hỏi đáp nối tiếp (Multi-turn RAG)",
        "query": "Chuyên ngành Hệ thống thông tin của ngành này trang bị kỹ năng gì?",
        "chat_history": [
            {"role": "user", "content": "Giới thiệu chuẩn đầu ra ngành Công nghệ thông tin mã 7480201."},
            {"role": "assistant", "content": "Chương trình Kỹ sư Công nghệ thông tin (mã 7480201) đào tạo các chuyên ngành chuyên sâu."},
        ],
        "expected_llm_calls": 2,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["hệ thống thông tin", "dữ liệu"],
    },
    {
        "flow_id": "F5",
        "flow_name": "Luồng 5: Hỏi đáp nối tiếp (Multi-turn RAG)",
        "query": "Nếu đạt điểm D thì có được học lại để cải thiện không?",
        "chat_history": [
            {"role": "user", "content": "Quy chế đào tạo quy định thế nào về học cải thiện điểm?"},
            {"role": "assistant", "content": "Sinh viên có thể đăng ký học lại học phần ở các học kỳ tiếp theo để cải thiện điểm."},
        ],
        "expected_llm_calls": 2,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["C", "D", "học lại"],
    },
    {
        "flow_id": "F5",
        "flow_name": "Luồng 5: Hỏi đáp nối tiếp (Multi-turn RAG)",
        "query": "Điểm rèn luyện có được tính vào tiêu chuẩn xét học bổng này không?",
        "chat_history": [
            {"role": "user", "content": "Cho em hỏi về quy chế xét cấp học bổng khuyến khích học tập."},
            {"role": "assistant", "content": "Học bổng khuyến khích học tập xét dựa trên điểm trung bình chung mở rộng trong học kỳ."},
        ],
        "expected_llm_calls": 2,
        "expected_chroma_queries": 1,
        "check_type": "grounded_rag",
        "expected_keywords": ["rèn luyện"],
    },
]


# ==============================================================================
# 2. TIỆN ÍCH HỖ TRỢ ĐO LƯỜNG & TƯƠNG THÍCH DỮ LIỆU
# ==============================================================================

def ensure_form_loader_compatibility() -> None:
    """
    Đảm bảo form_finder đọc được cả file drive_links.csv phân cách bằng dấu ';'
    nếu file bieu_mau.jsonl chưa tồn tại ở đường dẫn mặc định.
    """
    if config.FORMS_JSONL.exists():
        return

    candidate_csv = config.DRIVE_LINKS_CSV
    if not candidate_csv.exists() and (PROJECT_ROOT / "drive_links.csv").exists():
        candidate_csv = PROJECT_ROOT / "drive_links.csv"

    if not candidate_csv.exists():
        return

    original_loader = form_finder.load_drive_links

    def _patched_load_drive_links(
        csv_path: Path = candidate_csv,
        jsonl_path: Path = config.FORMS_JSONL,
    ) -> list[dict]:
        records = original_loader(csv_path=csv_path, jsonl_path=jsonl_path)
        if records:
            return records

        parsed: list[dict] = []
        with open(csv_path, mode="r", encoding="utf-8-sig") as f:
            sample = f.read(1024)
            f.seek(0)
            delimiter = ";" if ";" in sample and "," not in sample.splitlines()[0] else ","
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                file_name = (
                    row.get("filename")
                    or row.get("ten_file")
                    or row.get("file_name")
                    or row.get("name")
                    or ""
                ).strip()
                url = (row.get("url") or row.get("link") or row.get("drive_url") or "").strip()
                if not file_name or not url:
                    continue
                display_name = Path(file_name).stem.replace("_", " ").replace("-", " ").strip()
                norm_title = form_finder._normalize_for_match(file_name)
                parsed.append(
                    {
                        "id": "",
                        "form_code": "",
                        "form_name": display_name,
                        "file_name": file_name,
                        "display_name": display_name,
                        "url": url,
                        "text": "",
                        "norm_title": norm_title,
                        "norm_form_name": norm_title,
                        "norm_text": "",
                        "form_numbers": set(),
                        "title_keywords": form_finder._extract_keywords(file_name),
                        "text_keywords": set(),
                    }
                )
        return parsed

    form_finder.load_drive_links = _patched_load_drive_links


def pace_api_if_needed(rpm_sleep: float) -> None:
    """Chờ tự động nếu toàn bộ API key đang dính cooldown 429 hoặc theo độ trễ cấu hình."""
    try:
        wait_sec = models.get_wait_seconds_if_all_limited()
        if wait_sec > 0:
            print(f"  [Rate-Limit Guard] Đang chờ {wait_sec + 1.0:.1f}s để key hồi phục...")
            time.sleep(wait_sec + 1.0)
            return
    except Exception:
        pass
    if rpm_sleep > 0:
        time.sleep(rpm_sleep)


def is_doc_relevant(doc: Any, item: dict[str, Any]) -> bool:
    """
    Kiểm tra một Document truy xuất được có khớp Ground Truth hay không:
    - Ưu tiên khớp chính xác chunk_id
    - Dự phòng khớp file_name + đoạn nội dung đặc trưng (nếu ChromaDB từng re-index)
    """
    meta = getattr(doc, "metadata", {}) or {}
    content = unicodedata.normalize("NFC", getattr(doc, "page_content", "")).lower()

    chunk_id = meta.get("chunk_id")
    if chunk_id is not None and chunk_id in item.get("expected_chunk_ids", []):
        return True

    file_name = meta.get("file_name", "")
    if file_name in item.get("expected_file_names", []):
        snippets = [unicodedata.normalize("NFC", s).lower() for s in item.get("expected_snippets", [])]
        if any(s in content for s in snippets):
            return True

    return False


def compute_retrieval_metrics(ranked_docs: list[Any], item: dict[str, Any], max_k: int = 5) -> dict[str, float]:
    """Tính Recall@1, Recall@4 (TOP_K hệ thống), Recall@5 và MRR@5 cho một truy vấn."""
    hits = [is_doc_relevant(doc, item) for doc in ranked_docs[:max_k]]

    recall_at_1 = 1.0 if (len(hits) >= 1 and hits[0]) else 0.0
    recall_at_4 = 1.0 if any(hits[: config.TOP_K]) else 0.0
    recall_at_5 = 1.0 if any(hits[:5]) else 0.0

    mrr_at_5 = 0.0
    for rank_idx, is_hit in enumerate(hits[:5], start=1):
        if is_hit:
            mrr_at_5 = 1.0 / rank_idx
            break

    return {
        "recall@1": recall_at_1,
        "recall@4": recall_at_4,
        "recall@5": recall_at_5,
        "mrr@5": mrr_at_5,
    }


# ==============================================================================
# 3. THỰC NGHIỆM 1 — BẢNG 4.2: SO SÁNH HIỆU NĂNG CÁC PHƯƠNG PHÁP TRUY XUẤT
# ==============================================================================

def run_retrieval_experiment(
    eval_k: int = 5,
    rpm_sleep: float = 0.35,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Đánh giá 4 cấu hình truy xuất trên cùng bộ RETRIEVAL_BENCHMARK:
      1. BM25 (Sparse Retrieval)
      2. Dense Vector Search (Gemini Embedding)
      3. Hybrid Search (BM25 + Vector RRF)
      4. Hybrid Search + Reranker (Hệ thống đề xuất)
    """
    print("\n" + "=" * 78)
    print("BƯỚC 1: CHẠY THỰC NGHIỆM TRUY XUẤT (BẢNG 4.2 & HÌNH 4.1)")
    print("=" * 78)

    # Làm nóng cache ChromaDB & BM25 để tránh lệch cold-start ở truy vấn đầu tiên
    docs_in_store = retriever._ensure_corpus_cache()
    retriever._get_cached_bm25()
    print(f"Đã nạp sẵn {len(docs_in_store)} chunks từ ChromaDB collection '{config.COLLECTION_NAME}'.")

    # Làm nóng kết nối embedding
    _ = retriever._vector_search("quy chế đào tạo tín chỉ", candidate_k=2)
    pace_api_if_needed(rpm_sleep * max(1, item.get('expected_llm_calls', 1)))

    methods = [
        "BM25 (Sparse Retrieval)",
        "Dense Vector Search",
        "Hybrid Search (BM25 + Vector RRF)",
        "Hybrid Search + Reranker (Đề xuất)",
    ]
    records: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    detailed_logs: list[dict[str, Any]] = []

    fetch_k = max(config.CANDIDATE_K, eval_k * 3)
    rrf_k = 60

    for idx, item in enumerate(RETRIEVAL_BENCHMARK, start=1):
        query = item["query"]
        print(f"[{idx:02d}/{len(RETRIEVAL_BENCHMARK):02d}] Truy vấn {item['id']}: {query}")

        # 1. BM25 (Sparse Retrieval)
        t0 = time.perf_counter()
        bm25_top = retriever._bm25_search(query, candidate_k=eval_k)
        lat_bm25_ms = (time.perf_counter() - t0) * 1000.0
        m_bm25 = compute_retrieval_metrics(bm25_top, item, max_k=eval_k)
        m_bm25["latency_ms"] = lat_bm25_ms
        records["BM25 (Sparse Retrieval)"].append(m_bm25)

        # 2. Dense Vector Search
        pace_api_if_needed(rpm_sleep * max(1, item.get('expected_llm_calls', 1)))
        t0 = time.perf_counter()
        vec_top = retriever._vector_search(query, candidate_k=eval_k)
        lat_vec_ms = (time.perf_counter() - t0) * 1000.0
        m_vec = compute_retrieval_metrics(vec_top, item, max_k=eval_k)
        m_vec["latency_ms"] = lat_vec_ms
        records["Dense Vector Search"].append(m_vec)

        # 3. Hybrid Search (BM25 + Vector RRF, chưa Reranker)
        pace_api_if_needed(rpm_sleep * max(1, item.get('expected_llm_calls', 1)))
        t0 = time.perf_counter()
        vec_candidates = retriever._vector_search(query, candidate_k=fetch_k)
        bm25_candidates = retriever._bm25_search(query, candidate_k=fetch_k)

        fused_scores: dict[str, float] = {}
        doc_map: dict[str, Any] = {}
        for rank, doc in enumerate(vec_candidates, start=1):
            key = retriever._doc_unique_key(doc)
            doc_map[key] = doc
            fused_scores[key] = fused_scores.get(key, 0.0) + config.VECTOR_WEIGHT / (rrf_k + rank)

        for rank, doc in enumerate(bm25_candidates, start=1):
            key = retriever._doc_unique_key(doc)
            doc_map[key] = doc
            fused_scores[key] = fused_scores.get(key, 0.0) + config.BM25_WEIGHT / (rrf_k + rank)

        ranked_candidates = sorted(
            [(doc_map[k], score) for k, score in fused_scores.items()],
            key=lambda x: x[1],
            reverse=True,
        )[:fetch_k]
        lat_hybrid_ms = (time.perf_counter() - t0) * 1000.0

        hybrid_top = [doc for doc, _ in ranked_candidates[:eval_k]]
        m_hybrid = compute_retrieval_metrics(hybrid_top, item, max_k=eval_k)
        m_hybrid["latency_ms"] = lat_hybrid_ms
        records["Hybrid Search (BM25 + Vector RRF)"].append(m_hybrid)

        # 4. Hybrid Search + Reranker (Hệ thống đề xuất — đo đúng thứ tự xếp hạng của _rerank_candidates)
        t_rerank_start = time.perf_counter()
        overlap_scores: dict[str, float] = {}
        reranked_top = retriever._rerank_candidates(
            query=query,
            rrf_items=ranked_candidates,
            top_k=eval_k,
            overlap_out=overlap_scores,
        )
        lat_rerank_ms = lat_hybrid_ms + (time.perf_counter() - t_rerank_start) * 1000.0

        m_rerank = compute_retrieval_metrics(reranked_top, item, max_k=eval_k)
        m_rerank["latency_ms"] = lat_rerank_ms
        records["Hybrid Search + Reranker (Đề xuất)"].append(m_rerank)

        detailed_logs.append(
            {
                "id": item["id"],
                "category": item["category"],
                "query": query,
                "expected_chunk_ids": item["expected_chunk_ids"],
                "top1_reranked_chunk_id": reranked_top[0].metadata.get("chunk_id") if reranked_top else None,
                "top1_reranked_file": reranked_top[0].metadata.get("file_name") if reranked_top else None,
                "metrics": {
                    "bm25": m_bm25,
                    "vector": m_vec,
                    "hybrid_rrf": m_hybrid,
                    "hybrid_reranker": m_rerank,
                },
            }
        )

    rows = []
    for method_name in methods:
        df_m = pd.DataFrame(records[method_name])
        rows.append(
            {
                "Phương pháp": method_name,
                "Recall@1 (%)": round(df_m["recall@1"].mean() * 100.0, 2),
                f"Recall@{config.TOP_K} (%)": round(df_m["recall@4"].mean() * 100.0, 2),
                "Recall@5 (%)": round(df_m["recall@5"].mean() * 100.0, 2),
                "MRR@5": round(df_m["mrr@5"].mean(), 4),
                "Độ trễ trung bình (ms)": round(df_m["latency_ms"].mean(), 2),
            }
        )

    return pd.DataFrame(rows), detailed_logs


# ==============================================================================
# 4. THỰC NGHIỆM 2 — BẢNG 4.3: HIỆU NĂNG & CHI PHÍ API TRÊN 5 LUỒNG XỬ LÝ
# ==============================================================================

def evaluate_flow_correctness(item: dict[str, Any], result: dict[str, Any], llm_calls: int, chroma_queries: int) -> bool:
    """Đánh giá tính chính xác định tuyến & độ trung thực câu trả lời cho từng mẫu thử."""
    answer = result.get("answer", "")
    sources = result.get("sources", [])
    check_type = item["check_type"]

    if llm_calls != item["expected_llm_calls"] or chroma_queries != item["expected_chroma_queries"]:
        return False

    if check_type == "greeting_or_noise":
        return len(sources) == 0 and len(answer.strip()) > 0

    if check_type == "form_link":
        return (
            len(sources) >= 1
            and any("drive.google.com" in s.get("link_chi_tiet", "") for s in sources)
            and "drive.google.com" in answer
        )

    if check_type == "out_of_scope_refusal":
        return answer.strip() == "Mình chưa tìm thấy trong tài liệu." and len(sources) == 0

    if check_type == "grounded_rag":
        if answer.strip() == "Mình chưa tìm thấy trong tài liệu." or len(sources) == 0:
            return False
        ans_norm = unicodedata.normalize("NFC", answer).lower()
        has_citation = "[" in answer and "]" in answer
        kw_hits = sum(1 for kw in item.get("expected_keywords", []) if kw.lower() in ans_norm)
        min_kw = max(1, len(item.get("expected_keywords", [])) // 2)
        return has_citation and (kw_hits >= min_kw)

    return False


def run_flow_experiment(rpm_sleep: float = 1.0) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Chạy thực nghiệm end-to-end qua hàm chain.ask_rag() trên 5 luồng xử lý thực tế,
    tự động đếm số lượt gọi LLM và truy vấn ChromaDB trên từng truy vấn.
    """
    print("\n" + "=" * 78)
    print("BƯỚC 2: CHẠY THỰC NGHIỆM 5 LUỒNG XỬ LÝ HỆ THỐNG (BẢNG 4.3 & HÌNH 4.2)")
    print("=" * 78)

    ensure_form_loader_compatibility()

    # Bộ đếm động số lần gọi LLM và truy vấn ChromaDB trong từng truy vấn
    call_counter = {"llm": 0, "chroma": 0}

    orig_invoke_llm = chain._invoke_prompt_with_rotation
    vector_store = retriever.load_vector_store()
    orig_sim_search = type(vector_store).similarity_search_with_score

    def _counted_invoke_llm(*args: Any, **kwargs: Any) -> str:
        call_counter["llm"] += 1
        return orig_invoke_llm(*args, **kwargs)

    def _counted_sim_search(*args: Any, **kwargs: Any) -> Any:
        call_counter["chroma"] += 1
        return orig_sim_search(*args, **kwargs)

    chain._invoke_prompt_with_rotation = _counted_invoke_llm
    type(vector_store).similarity_search_with_score = _counted_sim_search

    flow_logs: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(SYSTEM_FLOW_BENCHMARK, start=1):
            if item["expected_llm_calls"] > 0 or item["expected_chroma_queries"] > 0:
                pace_api_if_needed(rpm_sleep * max(1, item.get('expected_llm_calls', 1)))

            call_counter["llm"] = 0
            call_counter["chroma"] = 0

            t0 = time.perf_counter()
            res = chain.ask_rag(
                question=item["query"],
                chat_history=item["chat_history"],
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0

            llm_used = call_counter["llm"]
            chroma_used = call_counter["chroma"]
            is_ok = evaluate_flow_correctness(item, res, llm_used, chroma_used)

            print(
                f"[{idx:02d}/{len(SYSTEM_FLOW_BENCHMARK):02d}] {item['flow_id']} | "
                f"LLM={llm_used} | Chroma={chroma_used} | {latency_ms:7.2f} ms | "
                f"Đạt={'CÓ' if is_ok else 'KHÔNG'} | Q: {item['query'][:48]}..."
            )

            flow_logs.append(
                {
                    "flow_id": item["flow_id"],
                    "flow_name": item["flow_name"],
                    "query": item["query"],
                    "standalone_query": res.get("standalone_query", ""),
                    "llm_calls": llm_used,
                    "chroma_queries": chroma_used,
                    "latency_ms": round(latency_ms, 2),
                    "is_accurate": int(is_ok),
                    "sources_count": len(res.get("sources", [])),
                    "answer_preview": res.get("answer", "")[:220].replace("\n", " "),
                }
            )
    finally:
        # Khôi phục nguyên trạng hàm gốc
        chain._invoke_prompt_with_rotation = orig_invoke_llm
        type(vector_store).similarity_search_with_score = orig_sim_search

    df_logs = pd.DataFrame(flow_logs)
    ordered_flows = [
        "Luồng 1: Chào hỏi & Lọc nhiễu đầu vào",
        "Luồng 2: Tra cứu Biểu mẫu (form_finder)",
        "Luồng 3: Ngoài phạm vi (Relevance Gate)",
        "Luồng 4: Hỏi đáp một lượt (Single-turn RAG)",
        "Luồng 5: Hỏi đáp nối tiếp (Multi-turn RAG)",
    ]

    summary_rows = []
    for fname in ordered_flows:
        sub = df_logs[df_logs["flow_name"] == fname]
        summary_rows.append(
            {
                "Luồng xử lý": fname,
                "Số mẫu thử": int(len(sub)),
                "Số lượt gọi LLM": round(float(sub["llm_calls"].mean()), 2),
                "Truy vấn ChromaDB": round(float(sub["chroma_queries"].mean()), 2),
                "Độ trễ trung bình (ms)": round(float(sub["latency_ms"].mean()), 2),
                "Tỷ lệ chính xác / Trung thực (%)": round(float(sub["is_accurate"].mean()) * 100.0, 2),
            }
        )

    return pd.DataFrame(summary_rows), flow_logs


# ==============================================================================
# 5. VẼ BIỂU ĐỒ BÁO CÁO (HÌNH 4.1 & HÌNH 4.2) CHUẨN XUẤT BẢN 300 DPI
# ==============================================================================

def configure_plot_style() -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8


def plot_figure_4_1(df_retrieval: pd.DataFrame, out_path: Path) -> None:
    """
    Hình 4.1: Biểu đồ cột nhóm so sánh Recall@1 (%), Recall@5 (%) và MRR@5 (%)
    giữa các phương pháp truy xuất trong Bảng 4.2.
    """
    configure_plot_style()

    short_labels = [
        "BM25\n(Sparse)",
        "Dense Vector\n(Gemini Emb.)",
        "Hybrid Search\n(BM25 + Vector RRF)",
        "Hybrid + Reranker\n(Hệ thống đề xuất)",
    ]
    x = np.arange(len(short_labels))
    width = 0.25

    recall_1 = df_retrieval["Recall@1 (%)"].to_numpy()
    recall_5 = df_retrieval["Recall@5 (%)"].to_numpy()
    mrr_5_pct = (df_retrieval["MRR@5"] * 100.0).to_numpy()

    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=300)

    bars1 = ax.bar(x - width, recall_1, width, label="Recall@1 (%)", color="#64748B", edgecolor="white")
    bars2 = ax.bar(x, recall_5, width, label="Recall@5 (%)", color="#2563EB", edgecolor="white")
    bars3 = ax.bar(x + width, mrr_5_pct, width, label="MRR@5 (%)", color="#0D9488", edgecolor="white")

    ax.set_title(
        "Hình 4.1. So sánh hiệu năng truy xuất thông tin giữa các phương pháp (Recall@1, Recall@5, MRR@5)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
        color="#0F172A",
    )
    ax.set_ylabel("Giá trị chỉ số (%)", fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=10, color="#1E293B")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )

    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã xuất biểu đồ: {out_path}")


def plot_figure_4_2(df_flows: pd.DataFrame, out_path: Path) -> None:
    """
    Hình 4.2: Trực quan hóa độ trễ trung bình (ms) và mức tiêu thụ tài nguyên API
    (Số lượt gọi LLM & Truy vấn ChromaDB) trên 5 luồng xử lý thực tế.
    """
    configure_plot_style()

    flow_short = [
        "Luồng 1:\nChào hỏi & Nhiễu",
        "Luồng 2:\nBiểu mẫu (Form)",
        "Luồng 3:\nRelevance Gate",
        "Luồng 4:\nSingle-turn RAG",
        "Luồng 5:\nMulti-turn RAG",
    ]
    latencies = df_flows["Độ trễ trung bình (ms)"].to_numpy()
    llm_calls = df_flows["Số lượt gọi LLM"].to_numpy()
    chroma_calls = df_flows["Truy vấn ChromaDB"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5), dpi=300)

    # Panel (a): Độ trễ trung bình (ms)
    colors_lat = ["#10B981", "#059669", "#F59E0B", "#2563EB", "#1D4ED8"]
    x = np.arange(len(flow_short))
    bars_lat = ax1.bar(x, latencies, width=0.55, color=colors_lat, edgecolor="white")
    ax1.set_title("(a) Độ trễ phản hồi trung bình theo luồng (ms)", fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax1.set_ylabel("Thời gian xử lý trung bình (ms)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(flow_short, fontsize=9, color="#1E293B")
    ax1.set_ylim(0, max(latencies.max() * 1.22, 100))
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar in bars_lat:
        h = bar.get_height()
        ax1.annotate(
            f"{h:.1f} ms",
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel (b): Chi phí lượt gọi API (LLM vs ChromaDB)
    w = 0.34
    b_llm = ax2.bar(x - w / 2, llm_calls, width=w, label="Số lượt gọi Gemini LLM", color="#DC2626", edgecolor="white")
    b_db = ax2.bar(x + w / 2, chroma_calls, width=w, label="Số truy vấn ChromaDB / Embedding", color="#0284C7", edgecolor="white")

    ax2.set_title("(b) Số lượt gọi API trung bình trên mỗi truy vấn", fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax2.set_ylabel("Số lượt gọi / truy vấn", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.set_xticks(x)
    ax2.set_xticklabels(flow_short, fontsize=9, color="#1E293B")
    ax2.set_ylim(0, max(max(llm_calls.max(), chroma_calls.max()) + 0.6, 2.5))
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bars in (b_llm, b_db):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.2f}".rstrip("0").rstrip(".") if h > 0 else "0",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#0F172A",
            )

    ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5, loc="upper left")

    fig.suptitle(
        "Hình 4.2. So sánh độ trễ và chi phí tài nguyên API giữa 5 luồng xử lý của hệ thống RAG-Edu-HUMG",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
        color="#0F172A",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã xuất biểu đồ: {out_path}")


# ==============================================================================
# 6. ĐIỂM VÀO CHÍNH (MAIN ENTRYPOINT)
# ==============================================================================

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Chạy thực nghiệm Chương 4 cho hệ thống RAG-Edu-HUMG")
    parser.add_argument("--eval-k", type=int, default=5, help="Số lượng kết quả top-k dùng tính Recall@k và MRR@k (mặc định: 5)")
    parser.add_argument("--rpm-sleep", type=float, default=0.5, help="Thời gian nghỉ giữa các lần gọi API Gemini (giây) để tránh lỗi 429")
    parser.add_argument("--retrieval-only", action="store_true", help="Chỉ chạy Bảng 4.2 & Hình 4.1 (bỏ qua phần gọi LLM của Bảng 4.3)")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results" / "chapter4"), help="Thư mục lưu bảng số liệu và hình ảnh")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    keys = models.get_api_keys()
    print(f"Khởi động thực nghiệm với {len(keys)} Gemini API key khả dụng | Model LLM: {config.GEMINI_LLM_MODEL}")

    # 1. Chạy Bảng 4.2 & Hình 4.1
    df_retrieval, retrieval_logs = run_retrieval_experiment(eval_k=args.eval_k, rpm_sleep=args.rpm_sleep)
    print("\n>>> KẾT QUẢ BẢNG 4.2 — SO SÁNH HIỆU NĂNG TRUY XUẤT <<<")
    print(df_retrieval.to_string(index=False))

    df_retrieval.to_csv(out_dir / "bang_4_2_retrieval.csv", index=False, encoding="utf-8-sig")
    (out_dir / "bang_4_2_retrieval.md").write_text(df_retrieval.to_markdown(index=False), encoding="utf-8")
    plot_figure_4_1(df_retrieval, out_dir / "hinh_4_1_retrieval_comparison.png")

    # 2. Chạy Bảng 4.3 & Hình 4.2
    flow_logs: list[dict[str, Any]] = []
    if not args.retrieval_only:
        df_flows, flow_logs = run_flow_experiment(rpm_sleep=max(args.rpm_sleep, 1.0))
        print("\n>>> KẾT QUẢ BẢNG 4.3 — HIỆU NĂNG & CHI PHÍ API TRÊN 5 LUỒNG XỬ LÝ <<<")
        print(df_flows.to_string(index=False))

        df_flows.to_csv(out_dir / "bang_4_3_flows.csv", index=False, encoding="utf-8-sig")
        (out_dir / "bang_4_3_flows.md").write_text(df_flows.to_markdown(index=False), encoding="utf-8")
        plot_figure_4_2(df_flows, out_dir / "hinh_4_2_flow_latency_cost.png")

    # 3. Lưu toàn bộ nhật ký chi tiết từng mẫu thử để phục vụ đối chiếu/phân tích lỗi
    raw_report = {
        "config": {
            "llm_model": config.GEMINI_LLM_MODEL,
            "embedding_model": config.GEMINI_EMBEDDING_MODEL,
            "candidate_k": config.CANDIDATE_K,
            "top_k": config.TOP_K,
            "eval_k": args.eval_k,
            "vector_weight": config.VECTOR_WEIGHT,
            "bm25_weight": config.BM25_WEIGHT,
        },
        "retrieval_details": retrieval_logs,
        "flow_details": flow_logs,
    }
    (out_dir / "detailed_eval_logs.json").write_text(
        json.dumps(raw_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nHoàn tất! Toàn bộ bảng số liệu và biểu đồ đã được lưu tại: {out_dir}")


if __name__ == "__main__":
    main()