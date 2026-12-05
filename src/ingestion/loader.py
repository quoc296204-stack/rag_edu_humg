import json
import logging
from pathlib import Path
import openpyxl
import pandas as pd
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

import config
from src.ingestion.cleaner import clean_documents

logger = logging.getLogger(__name__)


def _iter_docx_blocks(doc: DocxDocument):
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _load_docx_ordered(file_path: Path) -> list[Document]:
    doc = DocxDocument(str(file_path))
    blocks: list[str] = []

    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                blocks.append(text)
        elif isinstance(block, Table):
            table_rows: list[str] = []
            for row in block.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                dedup_cells: list[str] = []
                for cell in cells:
                    if not dedup_cells or dedup_cells[-1] != cell:
                        dedup_cells.append(cell)
                if any(dedup_cells):
                    table_rows.append(" | ".join(dedup_cells))
            if table_rows:
                blocks.append("\n".join(table_rows))

    content = "\n\n".join(blocks)
    if not content.strip():
        return []
    return [Document(page_content=content, metadata={"page": 1})]


def _clean_cell_str(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "none", "nat"}:
        return ""
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s


def _read_xlsx_sheets_unmerged(file_path: Path) -> dict[str, pd.DataFrame]:
    """Đọc toàn bộ sheet của file .xlsx và tự điền giá trị nếu có ô gộp (merged cells)."""
    wb = openpyxl.load_workbook(filename=str(file_path), data_only=True)
    sheets_data: dict[str, pd.DataFrame] = {}

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        merged_values: list[tuple[int, int, int, int, object]] = []
        for cell_range in list(ws.merged_cells.ranges):
            top_left_val = ws.cell(row=cell_range.min_row, column=cell_range.min_col).value
            merged_values.append(
                (cell_range.min_row, cell_range.max_row, cell_range.min_col, cell_range.max_col, top_left_val)
            )
            ws.unmerge_cells(str(cell_range))

        for min_r, max_r, min_c, max_c, val in merged_values:
            for r in range(min_r, max_r + 1):
                for c in range(min_c, max_c + 1):
                    ws.cell(row=r, column=c).value = val

        rows = list(ws.iter_rows(values_only=True))
        if rows:
            sheets_data[sheet_name] = pd.DataFrame(rows)

    wb.close()
    return sheets_data


def _detect_header_row_idx(rows: list[list[str]]) -> int:
    scan_limit = min(len(rows), 15)
    non_empty_counts = [sum(1 for cell in r if cell) for r in rows[:scan_limit]]
    if not non_empty_counts:
        return 0
    max_cols = max(non_empty_counts)
    if max_cols < 2:
        return 0
    threshold = max(2, int(max_cols * 0.6))
    for idx, count in enumerate(non_empty_counts):
        if count >= threshold:
            return idx
    return 0


def _load_excel_workbook(file_path: Path) -> list[Document]:
    """
    Đọc file Excel đào tạo:
    - Nếu bảng có cột 'Tên ngành' / 'Mã ngành' (như Tat_ca_nganh_HUMG_Full.xlsx):
      mỗi dòng (mỗi ngành) được tách thành 1 Document có cấu trúc rõ ràng theo từng mục.
    - Nếu là bảng Excel dạng khác (khung môn học theo kỳ): giữ nguyên theo từng sheet.
    """
    ext = file_path.suffix.lower()
    if ext == ".xlsx":
        sheets_map = _read_xlsx_sheets_unmerged(file_path)
    else:
        sheets_map = pd.read_excel(str(file_path), sheet_name=None, header=None)

    docs: list[Document] = []
    for sheet_idx, (sheet_name, df) in enumerate(sheets_map.items(), start=1):
        if df is None or df.empty:
            continue

        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue

        raw_rows: list[list[str]] = [
            [_clean_cell_str(cell) for cell in row] for row in df.values.tolist()
        ]
        raw_rows = [r for r in raw_rows if any(r)]
        if not raw_rows:
            continue

        header_idx = _detect_header_row_idx(raw_rows)
        header_row = raw_rows[header_idx]
        headers: list[str] = []
        seen_headers: dict[str, int] = {}
        for col_i, h in enumerate(header_row):
            col_name = h if h else f"Cột_{col_i + 1}"
            if col_name in seen_headers:
                seen_headers[col_name] += 1
                col_name = f"{col_name}_{seen_headers[col_name]}"
            else:
                seen_headers[col_name] = 1
            headers.append(col_name)

        lower_headers = [h.lower() for h in headers]
        is_major_catalog = "tên ngành" in lower_headers and "mã ngành" in lower_headers

        # TRƯỜNG HỢP 1: Bảng danh mục ngành đào tạo (mỗi dòng = 1 ngành với các Tab nội dung dài)
        if is_major_catalog:
            for row_offset, data_row in enumerate(raw_rows[header_idx + 1 :], start=header_idx + 2):
                row_dict: dict[str, str] = {}
                for col_i, val in enumerate(data_row):
                    if val and col_i < len(headers):
                        row_dict[headers[col_i]] = val

                ten_nganh = row_dict.get("Tên ngành", "")
                ma_nganh = row_dict.get("Mã ngành", "")
                loai_ct = row_dict.get("Loại chương trình", "")
                if not ten_nganh and not ma_nganh:
                    continue

                # Tách các trường thông tin ngắn gọn (tuyển sinh, học phí, chỉ tiêu) và các trường Tab dài
                short_fields: list[str] = []
                long_sections: list[str] = []

                for col_name, val in row_dict.items():
                    if col_name == "Link chi tiết":
                        continue
                    if len(val) > 160 or "\n" in val or col_name.lower().startswith("tab "):
                        long_sections.append(f"### {col_name}:\n{val}")
                    else:
                        short_fields.append(f"- {col_name}: {val}")

                blocks = [f"NGÀNH ĐÀO TẠO: {ten_nganh} (Mã ngành: {ma_nganh})"]
                if short_fields:
                    blocks.append("Thông tin chung & Tuyển sinh:\n" + "\n".join(short_fields))
                if long_sections:
                    blocks.extend(long_sections)

                docs.append(
                    Document(
                        page_content="\n\n".join(blocks),
                        metadata={
                            "page": row_offset,
                            "sheet_name": str(sheet_name),
                            "ma_nganh": ma_nganh,
                            "ten_nganh": ten_nganh,
                            "loai_chuong_trinh": loai_ct,
                            "link_chi_tiet": row_dict.get("Link chi tiết", ""),
                        },
                    )
                )
            continue

        # TRƯỜNG HỢP 2: Bảng Excel khung chương trình / danh sách môn học thông thường
        preamble_lines = [
            " - ".join(dict.fromkeys(c for c in r if c))
            for r in raw_rows[:header_idx]
            if any(r)
        ]
        record_lines: list[str] = []
        for data_row in raw_rows[header_idx + 1 :]:
            pairs = [
                f"{headers[i]}: {val}"
                for i, val in enumerate(data_row)
                if val and i < len(headers)
            ]
            if pairs:
                record_lines.append(" | ".join(pairs))

        sheet_blocks = [f"[Sheet: {sheet_name}]"]
        if preamble_lines:
            sheet_blocks.append("\n".join(preamble_lines))
        if record_lines:
            sheet_blocks.append("\n".join(record_lines))

        docs.append(
            Document(
                page_content="\n\n".join(sheet_blocks),
                metadata={"page": sheet_idx, "sheet_name": str(sheet_name)},
            )
        )

    return docs


def load_single_file(
    file_path: Path,
    category: str,
    base_dir: Path = config.BASE_DIR,
) -> list[Document]:
    ext = file_path.suffix.lower()
    try:
        if ext == ".pdf":
            docs = PyPDFLoader(str(file_path)).load()
        elif ext == ".docx":
            docs = _load_docx_ordered(file_path)
        elif ext in {".xlsx", ".xls"}:
            docs = _load_excel_workbook(file_path)
        elif ext in {".txt", ".md"}:
            docs = TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True).load()
        else:
            return []
    except Exception as exc:
        logger.error("Lỗi khi đọc file %s: %s", file_path, exc)
        return []

    try:
        rel_source = str(file_path.relative_to(base_dir))
    except ValueError:
        rel_source = str(file_path)

    for doc in docs:
        raw_page = doc.metadata.get("page", 0)
        page_num = int(raw_page) + 1 if ext == ".pdf" else int(raw_page or 1)

        doc.metadata.update(
            {
                "file_name": file_path.name,
                "file_stem": file_path.stem,
                "file_ext": ext,
                "category": category,
                "source": rel_source,
                "page": page_num,
                "sheet_name": doc.metadata.get("sheet_name", ""),
                "ma_nganh": doc.metadata.get("ma_nganh", ""),
                "ten_nganh": doc.metadata.get("ten_nganh", ""),
                "loai_chuong_trinh": doc.metadata.get("loai_chuong_trinh", ""),
                "link_chi_tiet": doc.metadata.get("link_chi_tiet", ""),
            }
        )

    return clean_documents(docs, min_length=config.MIN_CHUNK_LENGTH)


def load_all_documents(
    raw_dir: Path = config.RAW_DATA_DIR,
    processed_dir: Path = config.PROCESSED_DATA_DIR,
    save_processed: bool = True,
) -> list[Document]:
    all_docs: list[Document] = []

    if save_processed:
        processed_dir.mkdir(parents=True, exist_ok=True)

    for category in config.SOURCE_CATEGORIES:
        cat_dir = raw_dir / category
        if not cat_dir.exists():
            logger.warning("Thư mục danh mục chưa tồn tại: %s", cat_dir)
            continue

        out_cat_dir = processed_dir / category
        if save_processed:
            out_cat_dir.mkdir(parents=True, exist_ok=True)

        for file_path in sorted(cat_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
                continue
            if file_path.name.startswith("~$"):
                continue

            docs = load_single_file(file_path, category=category)
            if not docs:
                continue

            all_docs.extend(docs)

            if save_processed:
                out_txt = out_cat_dir / f"{file_path.stem}.txt"
                parts = []
                for d in docs:
                    if d.metadata.get("ten_nganh"):
                        label = f"Dòng {d.metadata['page']} | Ngành: {d.metadata['ten_nganh']} ({d.metadata['ma_nganh']})"
                    elif d.metadata.get("sheet_name"):
                        label = f"Sheet: {d.metadata['sheet_name']}"
                    else:
                        label = f"Trang {d.metadata['page']}"
                    parts.append(f"--- [{label}] ---\n{d.page_content}")
                out_txt.write_text("\n\n".join(parts), encoding="utf-8")

    if save_processed and all_docs:
        manifest_path = processed_dir / "manifest.json"
        summary: dict[str, int] = {}
        for d in all_docs:
            cat = d.metadata["category"]
            summary[cat] = summary.get(cat, 0) + 1
        manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return all_docs