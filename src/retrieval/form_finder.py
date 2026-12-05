import csv
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import config

# Các từ khóa kích hoạt ý định tìm biểu mẫu / thủ tục điền đơn
FORM_INTENT_KEYWORDS = (
    "biểu mẫu",
    "bieu mau",
    "mẫu đơn",
    "mau don",
    "mẫu số",
    "mau so",
    "đơn xin",
    "don xin",
    "đơn đề nghị",
    "don de nghi",
    "tải đơn",
    "tai don",
    "tải mẫu",
    "tai mau",
    "link tải",
    "link tai",
    "file đơn",
    "giấy đề nghị",
    "giay de nghi",
    "giấy tiếp nhận",
    "giay tiep nhan",
    "giấy hẹn",
    "giay hen",
    "phiếu đăng ký",
    "phieu dang ky",
    "bản cam kết",
    "ban cam ket",
    "điền đơn",
    "dien don",
    "viết đơn",
    "viet don",
    "nộp đơn",
    "nop don",
    "trình tự ký",
    "trinh tu ky",
    "xin bảo vệ đồ án",
    "xin bao ve do an",
    "xin cấp bảng điểm",
    "xin cap bang diem",
    "xin cấp lại bảng điểm",
    "xin cap lai bang diem",
    "xin cấp giấy chứng nhận",
    "xin cap giay chung nhan",
    "xin cấp lại giấy báo",
    "xin cap lai giay bao",
    "xin cấp lại mật khẩu",
    "xin cap lai mat khau",
    "xin đi thực tập",
    "xin di thuc tap",
    "xin học ghép",
    "xin hoc ghep",
    "xin hiệu chỉnh",
    "xin hieu chinh",
    "xin học chương trình thứ 2",
    "xin hoc chuong trinh thu 2",
    "xin làm đồ án",
    "xin lam do an",
    "xin mở lớp",
    "xin mo lop",
    "xin nghỉ học tạm thời",
    "xin nghi hoc tam thoi",
    "xin rút bớt học phần",
    "xin rut bot hoc phan",
    "xin rút học phần",
    "xin rut hoc phan",
    "xin thôi học",
    "xin thoi hoc",
    "xin nhập học trở lại",
    "xin nhap hoc tro lai",
    "xin trở lại học tập",
    "xin tro lai hoc tap",
    "xin xác nhận học phần",
    "xin xac nhan hoc phan",
    "cấp bản sao bằng",
    "cap ban sao bang",
    "xin hoãn thi",
    "xin hoan thi",
    "xin thi bù",
    "xin thi bu",
)

# Các từ dừng phổ biến cần loại bỏ khi so khớp tên biểu mẫu
STOPWORDS = {
    "cho", "toi", "minh", "em", "xin", "lay", "tai", "tim", "gui", "link",
    "file", "van", "ban", "bieu", "mau", "don", "ve", "viec", "cua", "nha",
    "truong", "humg", "hoc", "vien", "sinh", "duoc", "khong", "a", "nha", "nhe",
    "giup", "voi", "lam", "sao", "de", "co", "the", "doc", "docx", "pdf",
    "can", "nhung", "gi", "ai", "ky", "xac", "nhan", "nop", "o", "dau", "nhu",
    "the", "nao", "huong", "dan", "dien", "viet", "giay", "to", "ho", "so",
}

# Mở rộng từ đồng nghĩa phổ biến của sinh viên
QUERY_SYNONYMS: dict[str, set[str]] = {
    "bao luu": {"nghi", "hoc", "tam", "thoi"},
    "datn": {"do", "an", "tot", "nghiep"},
    "mat khau": {"mat", "khau", "dang", "ky", "hoc", "phan"},
    "password": {"mat", "khau", "dang", "ky", "hoc", "phan"},
    "sua thong tin": {"hieu", "chinh", "thong", "tin", "ho", "so"},
    "sai thong tin": {"hieu", "chinh", "thong", "tin", "ho", "so"},
    "mot cua": {"tiep", "nhan", "hen", "tra", "ket", "qua"},
    "bpmc": {"tiep", "nhan", "hen", "tra", "ket", "qua"},
    "song bang": {"chuong", "trinh", "thu"},
    "bang 2": {"chuong", "trinh", "thu"},
}


def _strip_accents(text: str) -> str:
    """Chuyển tiếng Việt có dấu sang không dấu và chuẩn hóa chữ thường."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    return text.lower()


def _normalize_for_match(text: str) -> str:
    """Chuẩn hóa chuỗi (bỏ đuôi file nếu có, bỏ dấu và ký tự đặc biệt)."""
    stem = Path(text).stem if "." in text and len(Path(text).suffix) <= 5 else text
    no_accent = _strip_accents(stem)
    cleaned = re.sub(r"[_\-\./\\:()]+", " ", no_accent)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_keywords(text: str) -> set[str]:
    norm = _normalize_for_match(text)
    return {t for t in norm.split() if len(t) >= 2 and t not in STOPWORDS}


def _expand_query_keywords(q_norm: str, base_keywords: set[str]) -> set[str]:
    expanded = set(base_keywords)
    for phrase, extra_tokens in QUERY_SYNONYMS.items():
        if phrase in q_norm:
            expanded.update(extra_tokens)
    return expanded


def _extract_form_numbers(text: str) -> set[str]:
    """Trích xuất mã số biểu mẫu (VD: 'Mẫu số 17' -> {'17'}, 'Mẫu số 1.2' -> {'1.2', '1 2'})."""
    norm = _strip_accents(text)
    codes: set[str] = set()
    for m in re.finditer(r"mau\s*so\s*:?\s*([0-9]+(?:[.\-][0-9]+)?[a-z]?)", norm):
        raw_code = m.group(1).strip()
        codes.add(raw_code)
        codes.add(raw_code.replace(".", " ").replace("-", " "))
    return codes


def load_drive_links(
    csv_path: Path = config.DRIVE_LINKS_CSV,
    jsonl_path: Path = config.FORMS_JSONL,
) -> list[dict]:
    """
    Đọc danh sách biểu mẫu ưu tiên từ bieu_mau_humg_rag.jsonl (đầy đủ mã mẫu, tên đơn,
    link Drive và hướng dẫn chi tiết), fallback sang drive_links.csv nếu chưa có file JSONL.
    """
    records: list[dict] = []

    if jsonl_path.exists():
        with open(jsonl_path, mode="r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                file_name = str(row.get("file_name", "")).strip()
                url = str(row.get("url", "")).strip()
                form_code = str(row.get("form_code", "")).strip()
                form_name = str(row.get("form_name", "")).strip()
                text = str(row.get("text", "")).strip()
                form_id = str(row.get("id", "")).strip()

                if not url or not (form_name or file_name):
                    continue

                if form_code and form_name:
                    display_name = f"{form_code} — {form_name}"
                elif form_name:
                    display_name = form_name
                else:
                    display_name = Path(file_name).stem.replace("_", " ").replace("-", " ").strip()

                title_blob = f"{form_code} {form_name} {Path(file_name).stem}"
                records.append(
                    {
                        "id": form_id,
                        "form_code": form_code,
                        "form_name": form_name or display_name,
                        "file_name": file_name or display_name,
                        "display_name": display_name,
                        "url": url,
                        "text": text,
                        "norm_title": _normalize_for_match(title_blob),
                        "norm_form_name": _normalize_for_match(form_name or file_name),
                        "norm_text": _normalize_for_match(text),
                        "form_numbers": _extract_form_numbers(f"{form_code} {text[:120]}"),
                        "title_keywords": _extract_keywords(title_blob),
                        "text_keywords": _extract_keywords(text),
                    }
                )
        if records:
            return records

    if not csv_path.exists():
        return []

    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_name = (
                row.get("filename")
                or row.get("ten_file")
                or row.get("file_name")
                or row.get("name")
                or ""
            ).strip()
            url = (
                row.get("url")
                or row.get("link")
                or row.get("drive_url")
                or ""
            ).strip()

            if not file_name or not url:
                continue

            display_name = Path(file_name).stem.replace("_", " ").replace("-", " ").strip()
            norm_title = _normalize_for_match(file_name)
            kw = _extract_keywords(file_name)
            records.append(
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
                    "title_keywords": kw,
                    "text_keywords": set(),
                }
            )
    return records


def has_form_intent(query: str) -> bool:
    """Kiểm tra nhanh câu hỏi của người dùng có đang yêu cầu tìm biểu mẫu/đơn từ hay không."""
    q_lower = query.lower().strip()
    q_no_accent = _strip_accents(q_lower)
    return any(kw in q_lower or kw in q_no_accent for kw in FORM_INTENT_KEYWORDS)


def search_forms(
    query: str,
    top_k: int = 5,
    threshold: float = config.FORM_MATCH_THRESHOLD,
    csv_path: Path = config.DRIVE_LINKS_CSV,
    jsonl_path: Path = config.FORMS_JSONL,
) -> list[dict]:
    """
    Tìm kiếm biểu mẫu khớp nhất từ dữ liệu biểu mẫu bằng kết hợp:
    - Khớp chính xác mã mẫu (VD: Mẫu số 17, Mẫu số 34)
    - Tỷ lệ trùng từ khóa trên tên biểu mẫu & mô tả chi tiết
    - Độ tương đồng chuỗi mờ (SequenceMatcher)
    """
    records = load_drive_links(csv_path=csv_path, jsonl_path=jsonl_path)
    if not records:
        return []

    q_norm = _normalize_for_match(query)
    q_base_kw = _extract_keywords(query)
    q_keywords = _expand_query_keywords(q_norm, q_base_kw)
    q_numbers = _extract_form_numbers(query)

    scored: list[dict] = []
    for item in records:
        target_form_norm = item["norm_form_name"]
        title_kw = item["title_keywords"]
        text_kw = item["text_keywords"]
        all_target_kw = title_kw | text_kw

        # 1. Điểm khớp mã số biểu mẫu (VD: "mẫu số 17", "mẫu số 34")
        code_bonus = 0.0
        if q_numbers and item["form_numbers"] & q_numbers:
            code_bonus = 0.55

        # 2. Điểm khớp từ khóa trên tên biểu mẫu và nội dung tóm tắt
        if q_keywords and all_target_kw:
            title_overlap = len(q_keywords & title_kw)
            total_overlap = len(q_keywords & all_target_kw)

            recall_q_title = title_overlap / len(q_keywords)
            recall_t_title = (title_overlap / len(title_kw)) if title_kw else 0.0
            recall_q_all = total_overlap / len(q_keywords)

            kw_score = (
                0.55 * recall_q_title
                + 0.25 * recall_t_title
                + 0.20 * recall_q_all
            )
        else:
            kw_score = 0.0

        # 3. Điểm tương đồng chuỗi tổng thể với tên biểu mẫu
        seq_score = SequenceMatcher(None, q_norm, target_form_norm).ratio()

        # 4. Thưởng nếu tên chuẩn hóa của biểu mẫu nằm trọn trong câu hỏi
        substring_bonus = 0.25 if (target_form_norm and target_form_norm in q_norm) else 0.0

        final_score = min(1.0, 0.72 * kw_score + 0.28 * seq_score + substring_bonus + code_bonus)
        if final_score >= threshold:
            scored.append(
                {
                    "id": item["id"],
                    "form_code": item["form_code"],
                    "form_name": item["form_name"],
                    "file_name": item["file_name"],
                    "display_name": item["display_name"],
                    "url": item["url"],
                    "text": item["text"],
                    "score": round(final_score, 3),
                }
            )

    scored.sort(key=lambda x: x["score"], reverse=True)

    # Nếu kết quả đầu tiên khớp rất chính xác và bỏ xa kết quả thứ 2, chỉ trả về bản ghi đúng nhất
    if len(scored) >= 2 and scored[0]["score"] >= 0.72 and (scored[0]["score"] - scored[1]["score"]) >= 0.18:
        return scored[:1]

    return scored[:top_k]


def format_form_reply(matches: list[dict]) -> str:
    """Tạo câu trả lời Markdown trực tiếp kèm link tải và hướng dẫn điền/nộp biểu mẫu."""
    lines = ["Dưới đây là biểu mẫu phù hợp với yêu cầu của bạn:\n"]
    for idx, m in enumerate(matches, start=1):
        title = m.get("display_name") or m["file_name"]
        file_note = f" (`{m['file_name']}`)" if m.get("file_name") and m["file_name"] != title else ""
        lines.append(f"{idx}. **{title}**{file_note}")
        lines.append(f"   - 📥 **Link biểu mẫu:** [Mở / Tải về từ Google Drive]({m['url']})")
        if m.get("text"):
            lines.append(f"   - 📋 **Thông tin & Hướng dẫn:** {m['text']}")
        lines.append("")

    lines.append(
        "*Nếu chưa đúng biểu mẫu cần tìm, bạn có thể nhập rõ hơn tên loại đơn hoặc mã mẫu "
        "(ví dụ: Mẫu số 17, đơn xin rút bớt học phần, đơn xin nghỉ học tạm thời, đơn xin hoãn thi...).*"
    )
    return "\n".join(lines)