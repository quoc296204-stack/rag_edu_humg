from langchain_core.documents import Document

from src.generation.chain import format_docs
from src.ingestion.cleaner import clean_documents, clean_text
from src.ingestion.dedup import deduplicate_documents
from src.ingestion.splitter import split_documents


def test_clean_text_vietnamese():
    raw = "Trang 1/10\n\nĐiều 1. Quy định chung\nSinh viên phải hoàn-\nthành các học phần bắt buộc.\n   \n\n\n"
    cleaned = clean_text(raw)
    assert "Trang 1/10" not in cleaned
    assert "hoànthành" in cleaned or "hoàn thành" in cleaned
    assert "\n\n\n" not in cleaned


def test_deduplicate_documents():
    d1 = Document(page_content="Điều 5. Chuẩn đầu ra ngoại ngữ bậc 3/6 theo khung năng lực.", metadata={})
    d2 = Document(page_content="Điều 5. Chuẩn đầu ra ngoại ngữ bậc 3/6 theo khung năng lực.", metadata={})
    d3 = Document(page_content="Chương trình đào tạo ngành Khoa học máy tính gồm 135 tín chỉ.", metadata={})

    unique, stats = deduplicate_documents([d1, d2, d3])
    assert len(unique) == 2
    assert stats["exact_duplicates_removed"] == 1


def test_split_and_format():
    docs = clean_documents(
        [
            Document(
                page_content=("Điều 10. Điều kiện xét tốt nghiệp đại học chính quy. " * 25),
                metadata={
                    "file_name": "chuan_dau_ra_cntt.pdf",
                    "category": "chuan_dau_ra",
                    "page": 3,
                },
            )
        ]
    )
    chunks = split_documents(docs, chunk_size=300, chunk_overlap=50, save_chunks=False)
    assert len(chunks) >= 2
    formatted = format_docs(chunks[:2])
    assert "chuan_dau_ra_cntt.pdf" in formatted
    assert "Trang: 3" in formatted