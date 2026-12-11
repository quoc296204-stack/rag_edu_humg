import json
import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from src.ingestion.dedup import deduplicate_documents

ACADEMIC_SEPARATORS = [
    "\n### ",
    "\n[Sheet:",
    "\nCHƯƠNG ",
    "\nChương ",
    "\nĐiều ",
    "\nPHỤ LỤC",
    "\nI. ",
    "\nII. ",
    "\nIII. ",
    "\nIV. ",
    "\nV. ",
    "\n\n",
    "\n1. ",
    "\n2. ",
    "\n3. ",
    "\n",
    ". ",
    "; ",
    " ",
    "",
]

SECTION_HEADER_RE = re.compile(
    r"^(###\s+[^\n]+|\[Sheet:[^\]]+\]|\[Mục:[^\]]+\]|Chương\s+[IVX\d]+[^\n]*|Điều\s+\d+[^\n]*|PHỤ LỤC[^\n]*|[IVX]+\.\s+[^\n]*)",
    re.IGNORECASE | re.MULTILINE,
)


def _detect_section_title(text: str, metadata: dict) -> str:
    ten_nganh = metadata.get("ten_nganh", "")
    ma_nganh = metadata.get("ma_nganh", "")
    match = SECTION_HEADER_RE.search(text)
    sub_sec = ""
    if match:
        sub_sec = match.group(1).replace("###", "").replace("[Mục:", "").rstrip("]").strip()

    if ten_nganh:
        base = f"{ten_nganh} ({ma_nganh})" if ma_nganh else ten_nganh
        return f"{base} - {sub_sec}" if sub_sec else base

    if metadata.get("sheet_name"):
        return f"Sheet: {metadata['sheet_name']}"
    if sub_sec:
        return sub_sec[:120]
    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    return first_line[:100]


def split_documents(
    documents: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    run_dedup: bool = True,
    save_chunks: bool = True,
) -> list[Document]:
    """Chia văn bản theo cấu trúc chương/điều hoặc từng Tab ngành đào tạo, khử trùng lặp và lưu JSONL."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=ACADEMIC_SEPARATORS,
        keep_separator=True,
    )

    filtered_chunks: list[Document] = []

    for doc in documents:
        doc_chunks = splitter.split_documents([doc])
        last_heading = ""

        for c in doc_chunks:
            content = c.page_content.strip()
            if len(content) < config.MIN_CHUNK_LENGTH:
                continue

            ten_nganh = c.metadata.get("ten_nganh", "")
            ma_nganh = c.metadata.get("ma_nganh", "")
            loai_ct = c.metadata.get("loai_chuong_trinh", "")
            sheet_name = c.metadata.get("sheet_name", "")
            file_stem = c.metadata.get("file_stem", "")

            headings_in_chunk = SECTION_HEADER_RE.findall(content)
            starts_with_heading = bool(SECTION_HEADER_RE.match(content))

            # Gắn ngữ cảnh định danh cố định vào đầu mỗi chunk cắt ra từ Excel hoặc văn bản dài
            if ten_nganh and not content.startswith("[Ngành:"):
                header_tag = f"[Ngành: {ten_nganh} | Mã ngành: {ma_nganh} | {loai_ct}]"
                content = f"{header_tag}\n{content}"
                c = Document(page_content=content, metadata=dict(c.metadata))
            elif sheet_name and not ten_nganh and not content.startswith("[Tệp:"):
                prefix = f"[Tệp: {file_stem} | Sheet: {sheet_name}]"
                content = f"{prefix}\n{content}"
                c = Document(page_content=content, metadata=dict(c.metadata))
            elif not ten_nganh and not sheet_name and not starts_with_heading and last_heading:
                clean_heading = last_heading.replace("###", "").strip()[:120]
                content = f"[Mục: {clean_heading}]\n{content}"
                c = Document(page_content=content, metadata=dict(c.metadata))

            if headings_in_chunk:
                last_heading = headings_in_chunk[-1].strip()

            filtered_chunks.append(c)

    if run_dedup:
        filtered_chunks, dedup_stats = deduplicate_documents(filtered_chunks)
    else:
        dedup_stats = {"input_count": len(filtered_chunks), "output_count": len(filtered_chunks)}

    for idx, chunk in enumerate(filtered_chunks):
        chunk.metadata["chunk_id"] = idx
        chunk.metadata["section_hint"] = _detect_section_title(chunk.page_content, chunk.metadata)
        chunk.metadata["word_count"] = len(chunk.page_content.split())

    if save_chunks and filtered_chunks:
        config.CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
        jsonl_path = config.CHUNKS_DIR / "chunks.jsonl"
        with open(jsonl_path, mode="w", encoding="utf-8") as f:
            for c in filtered_chunks:
                record = {
                    "chunk_id": c.metadata["chunk_id"],
                    "metadata": c.metadata,
                    "page_content": c.page_content,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        stats_path = config.CHUNKS_DIR / "split_stats.json"
        stats_path.write_text(json.dumps(dedup_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return filtered_chunks