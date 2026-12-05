import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.ingestion.indexer import build_vector_store, get_collection_stats
from src.ingestion.loader import load_all_documents
from src.ingestion.splitter import split_documents


def main():
    parser = argparse.ArgumentParser(description="Xây dựng Vector Index cho hệ thống RAG-Edu")
    parser.add_argument("--no-reset", action="store_true", help="Giữ lại dữ liệu cũ trong ChromaDB")
    parser.add_argument("--no-dedup", action="store_true", help="Tắt bước khử trùng lặp chunk")
    parser.add_argument("--stats", action="store_true", help="Chỉ xem thống kê Index hiện tại")
    args = parser.parse_args()

    if args.stats:
        print(get_collection_stats())
        return

    t0 = time.perf_counter()
    print(f"[1/3] Đang đọc & làm sạch tài liệu từ: {config.RAW_DATA_DIR} ({config.SOURCE_CATEGORIES})")
    docs = load_all_documents(save_processed=True)
    print(f"      -> Đã nạp {len(docs)} trang/tài liệu sạch (lưu bản text tại data/processed/).")

    if not docs:
        print("❌ Không tìm thấy tài liệu nào trong data/raw/. Dừng tiến trình.")
        return

    print(f"[2/3] Đang chia chunk (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})...")
    chunks = split_documents(docs, run_dedup=not args.no_dedup, save_chunks=True)
    print(f"      -> Thu được {len(chunks)} chunks hợp lệ (lưu preview tại data/chunks/chunks.jsonl).")

    print(f"[3/3] Đang tạo Embedding ({config.GEMINI_EMBEDDING_MODEL}) và lưu vào {config.CHROMA_DIR}...")
    build_vector_store(chunks, reset=not args.no_reset)

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"✅ Hoàn tất lập chỉ mục sau {elapsed}s!")


if __name__ == "__main__":
    main()