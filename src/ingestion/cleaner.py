import re
import unicodedata
from langchain_core.documents import Document

NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*Trang\s+\d+\s*(/\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*Page\s+\d+\s*(of\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-–—_=]{4,}\s*$"),
    re.compile(r"^\s*\d+\s*$"),
]


def normalize_unicode(text: str) -> str:
    """Chuẩn hóa bảng mã tiếng Việt về NFC và loại bỏ ký tự ẩn."""
    text = unicodedata.normalize("NFC", text)
    return text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")


def remove_noise_lines(text: str) -> str:
    """Loại bỏ số trang đứng lẻ và đường kẻ ngang nhiễu."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if any(pattern.match(line.strip()) for pattern in NOISE_LINE_PATTERNS):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def fix_broken_linebreaks(text: str) -> str:
    """Nối các dòng bị ngắt giữa câu do trích xuất PDF nhưng giữ nguyên đầu mục."""
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    lines = text.splitlines()
    merged: list[str] = []
    structural_prefix = re.compile(
        r"^(\d+[\.\)]|[a-zA-Z][\.\)]|[-•+*]|Chương\s+[IVX\d]+|Điều\s+\d+|Khoản\s+\d+|Mục\s+\d+|PHỤ LỤC)",
        re.IGNORECASE,
    )

    for line in lines:
        s = line.strip()
        if not s:
            merged.append("")
            continue
        if (
            merged
            and merged[-1]
            and not merged[-1].endswith((".", ":", ";", "?", "!", "|"))
            and not structural_prefix.match(s)
            and s[0].islower()
        ):
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)

    return "\n".join(merged)


def clean_text(text: str) -> str:
    """Làm sạch văn bản hành chính/đào tạo tiếng Việt."""
    if not text:
        return ""
    text = normalize_unicode(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = remove_noise_lines(text)
    text = fix_broken_linebreaks(text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_documents(documents: list[Document], min_length: int = 30) -> list[Document]:
    """Làm sạch danh sách Document và loại bỏ trang rỗng."""
    cleaned_docs: list[Document] = []
    for doc in documents:
        cleaned_content = clean_text(doc.page_content)
        if len(cleaned_content) < min_length:
            continue
        new_meta = dict(doc.metadata)
        new_meta["char_count"] = len(cleaned_content)
        cleaned_docs.append(Document(page_content=cleaned_content, metadata=new_meta))
    return cleaned_docs