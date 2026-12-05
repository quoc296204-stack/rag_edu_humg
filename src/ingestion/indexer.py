import shutil
import time
from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document

import config
from src.common.models import (
    get_api_keys,
    get_embeddings,
    get_next_api_key,
    get_wait_seconds_if_all_limited,
    is_rate_limit_error,
    mark_key_rate_limited,
)


def _add_batch_with_rotation(
    vector_store: Chroma,
    batch: list[Document],
    ids: list[str],
    max_rounds: int = 5,
) -> None:
    """Nhúng 1 lô tài liệu vào ChromaDB, tự động xoay vòng key nếu chạm giới hạn 429."""
    keys = get_api_keys()
    num_keys = len(keys)

    for round_num in range(1, max_rounds + 1):
        for _ in range(num_keys):
            wait_sec = get_wait_seconds_if_all_limited()
            if wait_sec > 0:
                sleep_time = round(wait_sec + 1.0, 1)
                print(f"      ! Toàn bộ {num_keys} key đang nghỉ giới hạn RPM, chờ {sleep_time}s...")
                time.sleep(sleep_time)

            key = get_next_api_key()
            key_label = keys.index(key) + 1 if key in keys else 1
            vector_store._embedding_function = get_embeddings(api_key=key)

            try:
                vector_store.add_documents(documents=batch, ids=ids)
                return
            except Exception as exc:
                if is_rate_limit_error(exc):
                    mark_key_rate_limited(key, cooldown_seconds=65.0)
                    if num_keys > 1:
                        print(f"      ! Key #{key_label} dính 429, tự động đổi sang key khác...")
                    continue
                raise

        if round_num < max_rounds:
            print(f"      ! Thử lại vòng {round_num}/{max_rounds}...")

    raise RuntimeError("Đã vượt giới hạn Gemini API trên toàn bộ key sau nhiều lần thử lại.")


def build_vector_store(
    chunks: list[Document],
    persist_directory: Path = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
    reset: bool = True,
    batch_size: int = config.EMBEDDING_BATCH_SIZE,
) -> Chroma:
    """Tạo embedding theo lô với Gemini Embeddings (xoay vòng API key) và lưu vào ChromaDB."""
    if not chunks:
        raise ValueError("Danh sách chunks rỗng. Hãy kiểm tra tài liệu nguồn trong data/raw/.")

    if reset and persist_directory.exists():
        shutil.rmtree(persist_directory)

    persist_directory.mkdir(parents=True, exist_ok=True)
    api_keys = get_api_keys()

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(persist_directory),
    )

    items_to_index: list[tuple[str, Document]] = []
    if not reset:
        raw = vector_store.get(include=["metadatas"])
        existing_ids = set(raw.get("ids") or [])
        for i, chunk in enumerate(chunks):
            cid = f"chunk_{chunk.metadata.get('chunk_id', i)}"
            if cid not in existing_ids:
                items_to_index.append((cid, chunk))
    else:
        items_to_index = [
            (f"chunk_{chunk.metadata.get('chunk_id', i)}", chunk)
            for i, chunk in enumerate(chunks)
        ]

    total = len(items_to_index)
    if total == 0:
        print("      -> Tất cả chunks đã tồn tại trong ChromaDB, không cần nhúng thêm.")
        return vector_store

    safe_batch_size = min(batch_size, 30)
    sleep_between_batches = 3.0 if len(api_keys) >= 2 else 21.0

    print(f"      -> Sử dụng {len(api_keys)} Gemini API key xoay vòng (lô {safe_batch_size} chunks)...")
    for start in range(0, total, safe_batch_size):
        end = min(start + safe_batch_size, total)
        batch_items = items_to_index[start:end]
        ids = [item[0] for item in batch_items]
        batch = [item[1] for item in batch_items]

        _add_batch_with_rotation(vector_store=vector_store, batch=batch, ids=ids)
        print(f"      -> Đã nhúng {end}/{total} chunks...")

        if end < total:
            time.sleep(sleep_between_batches)

    return vector_store


def load_vector_store(
    persist_directory: Path = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
) -> Chroma:
    """Tải ChromaDB đã lập chỉ mục."""
    if not persist_directory.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy cơ sở dữ liệu vector tại {persist_directory}. "
            "Vui lòng chạy `python scripts/build_index.py` trước."
        )
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(persist_directory),
    )


def get_collection_stats(
    persist_directory: Path = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
) -> dict:
    """Thống kê số lượng vector, danh mục và tên tệp trong ChromaDB."""
    if not persist_directory.exists():
        return {"exists": False, "total_chunks": 0, "by_category": {}, "files": []}

    vs = load_vector_store(persist_directory, collection_name)
    raw = vs.get(include=["metadatas"])
    metadatas = raw.get("metadatas") or []

    by_category: dict[str, int] = {}
    files: set[str] = set()
    for meta in metadatas:
        if not meta:
            continue
        cat = meta.get("category", "unknown")
        by_category[cat] = by_category.get(cat, 0) + 1
        if meta.get("file_name"):
            files.add(meta["file_name"])

    return {
        "exists": True,
        "total_chunks": len(metadatas),
        "by_category": by_category,
        "files": sorted(files),
    }