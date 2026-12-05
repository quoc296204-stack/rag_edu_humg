import hashlib
import re
from langchain_core.documents import Document

import config


def compute_content_hash(text: str) -> str:
    """Tạo mã băm SHA-256 trên văn bản đã chuẩn hóa khoảng trắng."""
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _word_shingles(text: str, n: int = 3) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        return set(words)
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union else 0.0


def deduplicate_documents(
    documents: list[Document],
    similarity_threshold: float = config.DEDUP_SIMILARITY_THRESHOLD,
) -> tuple[list[Document], dict]:
    """Loại bỏ chunk trùng lặp tuyệt đối (SHA-256) và trùng lặp gần đúng (Jaccard)."""
    unique_docs: list[Document] = []
    seen_hashes: set[str] = set()
    kept_shingles: list[set[str]] = []

    exact_dups = 0
    near_dups = 0

    for doc in documents:
        content_hash = compute_content_hash(doc.page_content)
        if content_hash in seen_hashes:
            exact_dups += 1
            continue

        shingles = _word_shingles(doc.page_content, n=3)
        if any(_jaccard_similarity(shingles, s) >= similarity_threshold for s in kept_shingles):
            near_dups += 1
            continue

        seen_hashes.add(content_hash)
        kept_shingles.append(shingles)

        meta = dict(doc.metadata)
        meta["content_hash"] = content_hash[:16]
        unique_docs.append(Document(page_content=doc.page_content, metadata=meta))

    stats = {
        "input_count": len(documents),
        "output_count": len(unique_docs),
        "exact_duplicates_removed": exact_dups,
        "near_duplicates_removed": near_dups,
    }
    return unique_docs, stats