import logging
import re
import unicodedata
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

import config
from src.ingestion.indexer import load_vector_store

logger = logging.getLogger("rag_edu.retriever")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

# Cache dữ liệu từ Chroma và các chỉ mục BM25 đã dựng sẵn để tránh đọc lại ổ đĩa / tokenize lại mỗi lần hỏi
_CORPUS_CACHE: dict = {
    "count": -1,
    "docs": [],
    "bm25_indexes": {},  # key: (category_or_all, file_name_or_all) -> (filtered_docs, bm25_obj)
    "space_logged": False,
}

# Từ dừng tiếng Việt phổ biến trong câu hỏi để tránh làm nhiễu BM25 và tỷ lệ phủ từ khóa
_VI_STOPWORDS: set[str] = {
    "là", "gì", "thế", "nào", "bao", "nhiêu", "mấy", "sao", "vậy", "nhỉ", "ạ",
    "của", "cho", "về", "trong", "ngoài", "trên", "dưới", "tại", "từ", "đến",
    "và", "hoặc", "hay", "nhưng", "mà", "thì", "nếu", "khi", "lúc", "sau", "trước",
    "các", "những", "một", "mỗi", "mọi", "từng", "cái", "con", "việc", "sự",
    "được", "bị", "có", "không", "chưa", "đã", "đang", "sẽ", "cần", "phải", "nên",
    "như", "theo", "để", "với", "bằng", "qua", "do", "vì", "bởi", "này", "đó", "kia",
    "em", "mình", "tôi", "bạn", "sinh", "viên", "thầy", "cô", "hỏi", "xin", "biết",
    "giải", "thích", "nghĩa", "hiểu", "nói", "quy", "định", "trường", "humg",
}

# Các cụm từ dấu hiệu cho thấy câu hỏi đang hỏi định nghĩa / khái niệm
_DEFINITION_CUES: tuple[str, ...] = (
    "là gì",
    "nghĩa là gì",
    "được hiểu",
    "khái niệm",
    "định nghĩa",
    "như thế nào",
)

# Từ khóa đặc trưng cho nhóm câu hỏi tuyển sinh / thông tin ngành đào tạo
_PROGRAM_CUES: tuple[str, ...] = (
    "ngành",
    "mã ngành",
    "tổ hợp",
    "xét tuyển",
    "điểm chuẩn",
    "chỉ tiêu",
    "học phí",
    "chương trình đào tạo",
    "ctđt",
    "cơ hội việc làm",
)


def reset_retriever_cache() -> None:
    """Xóa cache tài liệu và chỉ mục BM25 sau khi Re-index dữ liệu mới."""
    _CORPUS_CACHE["count"] = -1
    _CORPUS_CACHE["docs"] = []
    _CORPUS_CACHE["bm25_indexes"] = {}


def _tokenize_vi(text: str) -> list[str]:
    """Tách từ chuẩn hóa giữ nguyên mã ngành, mã học phần, tổ hợp môn (VD: 7480201, IT3080, A00)."""
    norm = unicodedata.normalize("NFC", text).lower()
    return re.findall(r"[a-z0-9àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]+", norm)


def _extract_content_tokens(text: str) -> list[str]:
    """Lọc bỏ từ dừng câu hỏi để giữ lại các từ khóa nội dung cốt lõi."""
    tokens = _tokenize_vi(text)
    filtered = [t for t in tokens if t not in _VI_STOPWORDS]
    return filtered if filtered else tokens


def _extract_bigrams(tokens: list[str]) -> set[str]:
    """Tạo tập cụm 2 từ liên tiếp để bắt khớp cụm thuật ngữ ngay cả khi toàn câu hỏi không trùng nguyên văn."""
    if len(tokens) < 2:
        return set()
    return {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}


def _match_metadata(meta: dict, category: str | None, file_name: str | None) -> bool:
    """Kiểm tra điều kiện lọc metadata cho nhánh BM25."""
    if category and category != "all" and meta.get("category") != category:
        return False
    if file_name and file_name != "all" and meta.get("file_name") != file_name:
        return False
    return True


def _ensure_corpus_cache() -> list[Document]:
    """
    Chỉ đọc toàn bộ ChromaDB khi số lượng record trong collection thay đổi
    (dùng collection.count() để tránh I/O thừa mỗi lần hỏi).
    """
    vector_store = load_vector_store()
    collection = getattr(vector_store, "_collection", None)

    if collection is not None:
        if not _CORPUS_CACHE["space_logged"]:
            col_meta = getattr(collection, "metadata", None) or {}
            logger.info("chroma_collection_space=%s", col_meta.get("hnsw:space", "l2 (default)"))
            _CORPUS_CACHE["space_logged"] = True

        current_count = collection.count()
        if current_count == _CORPUS_CACHE["count"] and _CORPUS_CACHE["docs"]:
            return _CORPUS_CACHE["docs"]

        raw = vector_store.get(include=["documents", "metadatas"])
        texts = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []
        docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(texts, metadatas)
            if text
        ]
        _CORPUS_CACHE["count"] = current_count
        _CORPUS_CACHE["docs"] = docs
        _CORPUS_CACHE["bm25_indexes"] = {}
        return docs

    # Fallback nếu không truy cập được _collection
    raw = vector_store.get(include=["documents", "metadatas"])
    texts = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    if len(texts) == _CORPUS_CACHE["count"] and _CORPUS_CACHE["docs"]:
        return _CORPUS_CACHE["docs"]

    docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metadatas)
        if text
    ]
    _CORPUS_CACHE["count"] = len(texts)
    _CORPUS_CACHE["docs"] = docs
    _CORPUS_CACHE["bm25_indexes"] = {}
    return docs


def _get_cached_bm25(
    category: str | None = None,
    file_name: str | None = None,
) -> tuple[list[Document], BM25Okapi | None]:
    """Lấy hoặc dựng (1 lần duy nhất) đối tượng BM25Okapi tương ứng với bộ lọc metadata."""
    all_docs = _ensure_corpus_cache()
    cache_key = (category or "all", file_name or "all")

    cached_entry = _CORPUS_CACHE["bm25_indexes"].get(cache_key)
    if cached_entry is not None:
        return cached_entry

    filtered_docs = [d for d in all_docs if _match_metadata(d.metadata, category, file_name)]
    if not filtered_docs:
        entry = ([], None)
        _CORPUS_CACHE["bm25_indexes"][cache_key] = entry
        return entry

    tokenized_corpus = [_tokenize_vi(d.page_content) for d in filtered_docs]
    bm25_obj = BM25Okapi(tokenized_corpus)
    entry = (filtered_docs, bm25_obj)
    _CORPUS_CACHE["bm25_indexes"][cache_key] = entry
    return entry


def _build_chroma_filter(
    category: str | None = None,
    file_name: str | None = None,
) -> dict | None:
    """Tạo bộ lọc metadata cho Chroma Vector Search."""
    conditions: list[dict] = []
    if category and category != "all":
        conditions.append({"category": category})
    if file_name and file_name != "all":
        conditions.append({"file_name": file_name})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _diversify_by_file(docs: list[Document], limit: int, max_per_file: int) -> list[Document]:
    """
    Giới hạn số ứng viên tối đa lấy từ cùng một tệp trong vòng lọc sơ bộ,
    tránh một bảng Excel nhiều dòng (52 ngành) chiếm trọn toàn bộ Top 20 ứng viên
    nhưng vẫn giữ đủ độ sâu cho tệp quy chế/chuẩn đầu ra dài.
    """
    selected: list[Document] = []
    overflow: list[Document] = []
    file_counts: dict[str, int] = {}

    for doc in docs:
        fname = doc.metadata.get("file_name", "")
        count = file_counts.get(fname, 0)
        if count < max_per_file:
            selected.append(doc)
            file_counts[fname] = count + 1
        else:
            overflow.append(doc)
        if len(selected) >= limit:
            return selected

    for doc in overflow:
        if len(selected) >= limit:
            break
        selected.append(doc)
    return selected


def _bm25_search(
    query: str,
    candidate_k: int,
    category: str | None = None,
    file_name: str | None = None,
) -> list[Document]:
    """Tìm kiếm chính xác theo từ khóa / mã số bằng BM25 đã cache."""
    filtered_docs, bm25 = _get_cached_bm25(category=category, file_name=file_name)
    if not filtered_docs or bm25 is None:
        return []

    query_tokens = _extract_content_tokens(query)
    if not query_tokens:
        return []

    core_phrase = " ".join(query_tokens)
    scores = bm25.get_scores(query_tokens)

    boosted_scores: list[tuple[int, float]] = []
    for idx, base_score in enumerate(scores):
        if base_score <= 0:
            continue
        score = float(base_score)
        if core_phrase and len(core_phrase) >= 3:
            doc_lower = unicodedata.normalize("NFC", filtered_docs[idx].page_content).lower()
            if core_phrase in doc_lower:
                score *= 1.35
        boosted_scores.append((idx, score))

    boosted_scores.sort(key=lambda x: x[1], reverse=True)
    matched_docs = [filtered_docs[idx] for idx, _ in boosted_scores]

    if file_name and file_name != "all":
        return matched_docs[:candidate_k]

    max_per_file = max(14, (candidate_k * 3) // 4)
    return _diversify_by_file(matched_docs, limit=candidate_k, max_per_file=max_per_file)


def _doc_unique_key(doc: Document) -> str:
    meta = doc.metadata
    if "chunk_id" in meta:
        return f"chunk_{meta['chunk_id']}"
    return f"{meta.get('file_name', '')}_{meta.get('page', 0)}_{hash(doc.page_content[:120])}"


def _vector_search(
    query: str,
    candidate_k: int,
    category: str | None = None,
    file_name: str | None = None,
    distances_out: dict[str, float] | None = None,
) -> list[Document]:
    """Tìm kiếm ngữ nghĩa bằng Vector Embeddings kèm lưu khoảng cách vector để kiểm tra độ liên quan."""
    vector_store = load_vector_store()
    chroma_filter = _build_chroma_filter(category=category, file_name=file_name)
    raw_k = candidate_k if (file_name and file_name != "all") else candidate_k * 2

    search_kwargs: dict = {"k": raw_k}
    if chroma_filter:
        search_kwargs["filter"] = chroma_filter

    raw_with_scores = vector_store.similarity_search_with_score(query, **search_kwargs)
    raw_docs: list[Document] = []
    for doc, dist in raw_with_scores:
        raw_docs.append(doc)
        if distances_out is not None:
            distances_out[_doc_unique_key(doc)] = float(dist)

    if file_name and file_name != "all":
        return raw_docs[:candidate_k]

    max_per_file = max(14, (candidate_k * 3) // 4)
    return _diversify_by_file(raw_docs, limit=candidate_k, max_per_file=max_per_file)


def _rerank_candidates(
    query: str,
    rrf_items: list[tuple[Document, float]],
    top_k: int,
    overlap_out: dict[str, float] | None = None,
) -> list[Document]:
    """
    Reranker chấm điểm lại các đoạn ứng viên (Top 20 -> giữ Top 4 tốt nhất)
    dựa trên điểm hợp nhất RRF, tỷ lệ phủ từ khóa + bigram, khớp cụm định nghĩa
    và thưởng khớp chính xác mã số / tên ngành.
    """
    if not rrf_items:
        return []

    norm_query = unicodedata.normalize("NFC", query).lower().strip()
    content_tokens = _extract_content_tokens(query)
    query_token_set = set(content_tokens)
    query_bigrams = _extract_bigrams(content_tokens)
    core_phrase = " ".join(content_tokens)

    is_definition_query = any(cue in norm_query for cue in _DEFINITION_CUES)
    is_program_query = any(cue in norm_query for cue in _PROGRAM_CUES)

    # Phát hiện các mã số / mã môn / tổ hợp xét tuyển trong câu hỏi (VD: 7480201, IT3080, A00, PT1)
    code_tokens = set(re.findall(r"\b[a-zA-Z]{0,4}\d{2,7}\b", norm_query))
    max_rrf = max(score for _, score in rrf_items) or 1.0

    rescored: list[tuple[Document, float]] = []
    for doc, rrf_score in rrf_items:
        doc_key = _doc_unique_key(doc)
        doc_text_lower = unicodedata.normalize("NFC", doc.page_content).lower()
        doc_raw_tokens = _tokenize_vi(doc.page_content)
        doc_tokens = set(doc_raw_tokens)
        doc_bigrams = _extract_bigrams(_extract_content_tokens(doc.page_content))
        section_hint = unicodedata.normalize("NFC", str(doc.metadata.get("section_hint", ""))).lower()
        ten_nganh = unicodedata.normalize("NFC", str(doc.metadata.get("ten_nganh", ""))).lower().strip()
        ma_nganh = unicodedata.normalize("NFC", str(doc.metadata.get("ma_nganh", ""))).lower().strip()

        # 1. Điểm xếp hạng hợp nhất từ Vector + BM25 (chuẩn hóa về [0, 1])
        norm_rrf = rrf_score / max_rrf

        # 2. Tỷ lệ phủ từ khóa đơn & cụm 2 từ liên tiếp (bigram)
        if query_token_set:
            token_overlap = len(query_token_set & doc_tokens) / len(query_token_set)
        else:
            token_overlap = 0.0

        bigram_overlap = (
            len(query_bigrams & doc_bigrams) / len(query_bigrams)
            if query_bigrams
            else token_overlap
        )

        if overlap_out is not None:
            overlap_out[doc_key] = token_overlap

        # 3. Thưởng khớp chính xác mã ngành / mã học phần / tổ hợp
        code_bonus = 0.0
        if code_tokens:
            matched_codes = sum(1 for code in code_tokens if code in doc_text_lower)
            code_bonus = 0.35 * (matched_codes / len(code_tokens))

        # 4. Thưởng khớp cụm từ khóa, tiêu đề Điều/Chương & mẫu câu định nghĩa
        phrase_bonus = 0.12 * bigram_overlap
        if core_phrase and len(core_phrase) >= 3:
            if core_phrase in doc_text_lower:
                phrase_bonus += 0.12
            if core_phrase in section_hint or core_phrase in doc_text_lower[:140]:
                phrase_bonus += 0.10
            if is_definition_query and re.search(
                rf"\b{re.escape(core_phrase)}\s*(\([^)]+\))?\s*là\b",
                doc_text_lower,
            ):
                phrase_bonus += 0.25

        # Thưởng nhẹ nếu nhiều từ khóa câu hỏi xuất hiện ngay trong tiêu đề Điều/Mục
        if section_hint and query_token_set:
            sec_tokens = set(_tokenize_vi(section_hint))
            sec_overlap = len(query_token_set & sec_tokens) / len(query_token_set)
            if sec_overlap >= 0.4:
                phrase_bonus += 0.08 * sec_overlap

        # 5. Điều chỉnh ưu tiên ngành học khi câu hỏi có/không nhắc tên ngành cụ thể
        major_adjust = 0.0
        if ten_nganh or ma_nganh:
            matched_major = (ten_nganh and ten_nganh in norm_query) or (
                ma_nganh and ma_nganh in norm_query
            )
            if matched_major:
                major_adjust = 0.30
            elif not is_program_query and not code_tokens:
                # Tránh 52 dòng bảng ngành làm nhiễu các câu hỏi quy chế/khái niệm chung
                major_adjust = -0.12

        final_score = (
            0.48 * norm_rrf
            + 0.22 * token_overlap
            + code_bonus
            + phrase_bonus
            + major_adjust
        )
        rescored.append((doc, final_score))

    rescored.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in rescored[:top_k]]


def retrieve_documents(
    query: str,
    top_k: int = config.TOP_K,
    candidate_k: int = config.CANDIDATE_K,
    category: str | None = None,
    file_name: str | None = None,
) -> list[Document]:
    """
    Quy trình truy xuất 3 bước + Chốt chặn độ liên quan (Relevance Gate):
    1. Lọc metadata (category, file_name)
    2. Hybrid Search (Vector + BM25) hợp nhất bằng RRF -> lấy Top 20 ứng viên
    3. Reranker chấm điểm lại -> giữ Top 4 đoạn tốt nhất
    4. Loại bỏ kết quả nếu truy vấn vô nghĩa / ngoài phạm vi tài liệu
    """
    if not _tokenize_vi(query):
        logger.info("query=%r | blocked_by=empty_tokens", query)
        return []

    fetch_k = max(candidate_k, top_k * 3)
    vec_distances: dict[str, float] = {}
    vec_docs = _vector_search(
        query,
        candidate_k=fetch_k,
        category=category,
        file_name=file_name,
        distances_out=vec_distances,
    )
    bm25_docs = _bm25_search(query, candidate_k=fetch_k, category=category, file_name=file_name)

    # Reciprocal Rank Fusion (RRF, k=60)
    rrf_k = 60
    fused_scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for rank, doc in enumerate(vec_docs, start=1):
        key = _doc_unique_key(doc)
        doc_map[key] = doc
        fused_scores[key] = fused_scores.get(key, 0.0) + config.VECTOR_WEIGHT / (rrf_k + rank)

    for rank, doc in enumerate(bm25_docs, start=1):
        key = _doc_unique_key(doc)
        doc_map[key] = doc
        fused_scores[key] = fused_scores.get(key, 0.0) + config.BM25_WEIGHT / (rrf_k + rank)

    ranked_candidates = sorted(
        [(doc_map[k], score) for k, score in fused_scores.items()],
        key=lambda x: x[1],
        reverse=True,
    )[:fetch_k]

    overlap_scores: dict[str, float] = {}
    top_docs = _rerank_candidates(
        query=query,
        rrf_items=ranked_candidates,
        top_k=top_k,
        overlap_out=overlap_scores,
    )
    if not top_docs:
        logger.info("query=%r | blocked_by=no_candidates | bm25_hits=0", query)
        return []

    max_overlap = max(overlap_scores.get(_doc_unique_key(d), 0.0) for d in top_docs)
    top1_dist = min(
        (vec_distances.get(_doc_unique_key(d), 999.0) for d in top_docs),
        default=999.0,
    )

    # Chốt chặn độ liên quan (Relevance Gate)
    if not bm25_docs and max_overlap == 0.0:
        logger.info(
            "query=%r | blocked_by=relevance_gate_no_bm25 | top1_dist=%.4f | bm25_hits=0 | max_overlap=0.00",
            query,
            top1_dist,
        )
        return []

    if max_overlap == 0.0 and top1_dist > 1.05:
        logger.info(
            "query=%r | blocked_by=relevance_gate_dist | top1_dist=%.4f | bm25_hits=%d | max_overlap=0.00",
            query,
            top1_dist,
            len(bm25_docs),
        )
        return []

    logger.info(
        "query=%r | blocked_by=passed | top1_dist=%.4f | bm25_hits=%d | max_overlap=%.2f",
        query,
        top1_dist,
        len(bm25_docs),
        max_overlap,
    )

    # Sắp xếp lại các chunk thuộc cùng một tệp theo thứ tự tự nhiên để LLM đọc liền mạch
    top_docs.sort(
        key=lambda d: (
            d.metadata.get("file_name", ""),
            d.metadata.get("page", 0),
            d.metadata.get("chunk_id", 0),
        )
    )
    return top_docs