import logging
import shutil
import threading
import time
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document

import config
from src.common.models import (
    AllKeysExhaustedError,
    get_api_keys,
    get_embeddings,
    get_wait_seconds_if_all_limited,
)

logger = logging.getLogger("rag_edu.indexer")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

_STORE_CACHE_LOCK = threading.Lock()
_VECTOR_STORE_CACHE: dict[tuple[str, str], Chroma] = {}


def clear_vector_store_cache() -> None:
    """Xóa cache ChromaDB trong tiến trình hiện tại trước khi lập chỉ mục lại."""
    with _STORE_CACHE_LOCK:
        _VECTOR_STORE_CACHE.clear()
    try:
        chromadb.api.client.SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def _open_chroma_store(persist_directory: Path, collection_name: str) -> Chroma:
    """Ưu tiên mở ChromaDB bằng PersistentClient gốc (lõi Rust nhanh) trên mọi luồng."""
    persist_str = str(persist_directory.resolve())
    embeddings = get_embeddings()

    try:
        native_client = chromadb.PersistentClient(path=persist_str)
        return Chroma(
            client=native_client,
            collection_name=collection_name,
            embedding_function=embeddings,
        )
    except Exception as exc:
        logger.warning(
            "Khởi tạo PersistentClient gốc thất bại (%s), chuyển sang SegmentAPI...",
            exc,
        )
        try:
            chromadb.api.client.SharedSystemClient.clear_system_cache()
        except Exception:
            pass

        fallback_settings = Settings(
            chroma_api_impl="chromadb.api.segment.SegmentAPI",
            is_persistent=True,
            persist_directory=persist_str,
            anonymized_telemetry=False,
        )
        return Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_str,
            client_settings=fallback_settings,
        )


def _add_batch_with_rotation(
    vector_store: Chroma,
    batch: list[Document],
    ids: list[str],
    max_cooldown_waits: int = 5,
) -> None:
    """Nhúng 1 lô tài liệu nguyên vẹn vào ChromaDB; tạm dừng có kiểm soát nếu toàn bộ key cooldown."""
    for cycle in range(1, max_cooldown_waits + 1):
        try:
            vector_store.add_documents(documents=batch, ids=ids)
            return
        except AllKeysExhaustedError as exc:
            wait_sec = exc.wait_seconds if exc.wait_seconds > 0 else get_wait_seconds_if_all_limited()
            if wait_sec <= 0 or cycle >= max_cooldown_waits:
                logger.error("Dừng nạp lô embedding vì không còn API key khả dụng: %s", exc)
                raise

            sleep_time = round(wait_sec + 1.0, 1)
            logger.warning(
                "Toàn bộ API key đang tạm nghỉ quota (vòng chờ %d/%d). Tạm dừng %.1fs trước khi thử lại lô này...",
                cycle,
                max_cooldown_waits,
                sleep_time,
            )
            print(f"      ! Toàn bộ API key đang nghỉ quota, tạm dừng {sleep_time}s rồi tiếp tục...")
            time.sleep(sleep_time)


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

    clear_vector_store_cache()

    if reset and persist_directory.exists():
        shutil.rmtree(persist_directory)

    persist_directory.mkdir(parents=True, exist_ok=True)
    api_keys = get_api_keys()

    vector_store = _open_chroma_store(persist_directory, collection_name)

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

    clear_vector_store_cache()
    try:
        from src.retrieval.retriever import reset_retriever_cache

        reset_retriever_cache()
    except Exception:
        pass

    return vector_store


def load_vector_store(
    persist_directory: Path = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
) -> Chroma:
    """Tải ChromaDB đã lập chỉ mục (có cache an toàn đa luồng cho Streamlit)."""
    if not persist_directory.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy cơ sở dữ liệu vector tại {persist_directory}. "
            "Vui lòng chạy `python scripts/build_index.py` trước."
        )

    cache_key = (str(persist_directory.resolve()), collection_name)
    with _STORE_CACHE_LOCK:
        cached = _VECTOR_STORE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        store = _open_chroma_store(persist_directory, collection_name)
        _VECTOR_STORE_CACHE[cache_key] = store
        return store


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