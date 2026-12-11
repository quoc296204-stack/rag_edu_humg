from collections import deque
import json
import sys
import time
import unicodedata
from pathlib import Path
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.common.models import get_api_keys, get_wait_seconds_if_all_limited
from src.common.quota_tracker import get_quota_status
from src.generation.chain import stream_rag
from src.ingestion.indexer import get_collection_stats
from src.retrieval.form_finder import load_drive_links

st.set_page_config(
    page_title="RAG-Edu-HUMG| Trợ lý Quy chế, Chuẩn đầu ra & Chương trình đào tạo",
    page_icon="🎓",
    layout="wide",
)

CATEGORY_LABELS = {
    "all": "📚 Tất cả tài liệu",
    "chuan_dau_ra": "🎯 Chuẩn đầu ra",
    "chuong_trinh": "📖 Chương trình đào tạo",
    "quy_che": "📜 Quy chế đào tạo",
}

SAMPLE_QUESTIONS = [
    "Ngành Công nghệ thông tin mã ngành bao nhiêu, xét tuyển tổ hợp nào và học phí thế nào?",
    "Tín chỉ là gì và điều kiện chuẩn đầu ra ngoại ngữ để xét tốt nghiệp ra sao?",
    "Cho mình xin biểu mẫu đơn xin rút học phần hoặc bảo lưu.",
]

SESSION_MAX_REQUESTS_PER_MIN = 12
SESSION_COOLDOWN_SEC = 2.0


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_collection_stats() -> dict:
    """Cache thống kê metadata ChromaDB trong 60s để tránh quét lại ổ đĩa mỗi lượt chat."""
    return get_collection_stats()


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_drive_links() -> list[dict]:
    """Cache danh sách biểu mẫu Google Drive trong 60s."""
    return load_drive_links()


@st.cache_data(show_spinner=False)
def get_files_by_category(all_indexed_files: tuple[str, ...]) -> dict[str, list[str]]:
    """Ánh xạ từng danh mục (category) tới danh sách tên tệp thuộc danh mục đó."""
    mapping: dict[str, set[str]] = {
        "all": set(all_indexed_files),
        "chuan_dau_ra": set(),
        "chuong_trinh": set(),
        "quy_che": set(),
    }

    # 1. Đọc từ chunks.jsonl để lấy đúng metadata category & file_name đã index
    chunks_path = ROOT_DIR / "data" / "chunks" / "chunks.jsonl"
    if chunks_path.exists():
        try:
            with open(chunks_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    meta = record.get("metadata", record)
                    cat = meta.get("category")
                    fname = meta.get("file_name")
                    if fname:
                        mapping["all"].add(fname)
                        if cat in mapping:
                            mapping[cat].add(fname)
        except Exception:
            pass

    # 2. Bổ sung từ thư mục data/raw/<category> nếu file chưa có trong mapping
    for cat in ("chuan_dau_ra", "chuong_trinh", "quy_che"):
        raw_dir = ROOT_DIR / "data" / "raw" / cat
        if raw_dir.exists():
            for p in raw_dir.iterdir():
                if p.is_file() and not p.name.startswith("."):
                    if not all_indexed_files or p.name in mapping["all"]:
                        mapping[cat].add(p.name)

    return {k: sorted(v) for k, v in mapping.items()}


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Xin chào! Tôi là **Trợ lý Tư vấn Đào tạo RAG-Edu-HUMG**.\n\n"
                    "Bạn có thể hỏi tôi về **quy chế đào tạo**, **chuẩn đầu ra**, **thông tin tuyển sinh & chương trình đào tạo các ngành**, "
                    "hoặc tra cứu nhanh **biểu mẫu hành chính & hướng dẫn điền đơn**."
                ),
                "sources": [],
            }
        ]
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "req_timestamps" not in st.session_state:
        st.session_state.req_timestamps = deque()


def _check_session_rate_limit(
    max_per_minute: int = SESSION_MAX_REQUESTS_PER_MIN,
    cooldown_sec: float = SESSION_COOLDOWN_SEC,
) -> str | None:
    """Giới hạn tần suất gửi câu hỏi theo phiên để chống spam tốn quota Embedding/LLM."""
    now = time.monotonic()
    timestamps: deque[float] = st.session_state.req_timestamps

    while timestamps and (now - timestamps[0]) > 60.0:
        timestamps.popleft()

    if timestamps and (now - timestamps[-1]) < cooldown_sec:
        wait_s = max(1, int(round(cooldown_sec - (now - timestamps[-1]))))
        return f"⏳ Bạn thao tác hơi nhanh, vui lòng đợi khoảng {wait_s} giây rồi gửi câu hỏi tiếp theo nhé!"

    if len(timestamps) >= max_per_minute:
        wait_s = max(1, int(round(60.0 - (now - timestamps[0]))))
        return (
            f"⏳ Bạn đã gửi tối đa **{max_per_minute} câu hỏi/phút**. "
            f"Vui lòng đợi khoảng **{wait_s} giây** trước khi tiếp tục nhé!"
        )

    timestamps.append(now)
    return None


def _is_not_found_text(answer: str) -> bool:
    norm = unicodedata.normalize("NFC", str(answer or "")).strip().lower().rstrip(".")
    return not norm or norm.startswith("mình chưa tìm thấy trong tài liệu")


def render_sources(sources: list[dict]):
    if not sources:
        return
    with st.expander(f"🔎 Xem {len(sources)} nguồn tài liệu trích dẫn", expanded=False):
        for idx, src in enumerate(sources, start=1):
            is_non_paged = (
                src.get("page") is None
                or src.get("file_name", "").lower().endswith((".txt", ".md", ".docx"))
            )
            if src.get("ten_nganh"):
                loc_text = f"Ngành: **{src['ten_nganh']}** (`{src['ma_nganh']}`)"
            elif src.get("sheet_name"):
                loc_text = f"Sheet: `{src['sheet_name']}`"
            elif is_non_paged:
                loc_text = f"Mục: *{src['section']}*" if src.get("section") else "Toàn văn"
            else:
                section_info = f" | Mục: *{src['section']}*" if src.get("section") else ""
                loc_text = f"Trang `{src['page']}`{section_info}"

            st.markdown(
                f"**{idx}. {src['file_name']}** — Danh mục: `{src['category']}` | {loc_text}"
            )
            if src.get("link_chi_tiet"):
                st.markdown(f"🔗 Liên kết: [{src['link_chi_tiet']}]({src['link_chi_tiet']})")
            st.caption(src["snippet"])
            if idx < len(sources):
                st.divider()


def render_quota_widget():
    """Hiển thị mức sử dụng hạn mức API trong ngày cho người dùng trên thanh bên."""
    try:
        num_keys = len(get_api_keys())
    except Exception:
        num_keys = 1

    q_status = get_quota_status(num_keys=num_keys)
    wait_sec = get_wait_seconds_if_all_limited()

    with st.expander("📊 Hạn mức sử dụng hôm nay", expanded=True):
        llm_ratio = min(1.0, q_status["llm_used"] / max(1, q_status["llm_limit"]))
        st.progress(
            llm_ratio,
            text=f"Lượt hỏi đáp AI: {q_status['llm_used']}/{q_status['llm_limit']} (Còn {q_status['llm_remaining']})",
        )
        st.caption(
            f"Tra cứu ngữ nghĩa: {q_status['embedding_used']}/{q_status['embedding_limit']} "
            f"• Tốc độ: {q_status['current_rpm']}/{q_status['rpm_limit']} lượt/phút"
        )
        if wait_sec > 0:
            st.warning(f"Hệ thống đang quá tải nhẹ, vui lòng đợi ~{int(wait_sec)}s.")
        elif q_status["llm_remaining"] == 0:
            st.error("Đã hết lượt hỏi đáp AI miễn phí trong ngày (tự đặt lại vào ngày mai).")


def main():
    init_state()
    stats = get_cached_collection_stats()
    files_by_cat = get_files_by_category(tuple(stats.get("files", [])))

    with st.sidebar:
        st.title("🎓 RAG-Edu-HUMG")
        st.divider()

        st.subheader("⚙️ Bộ lọc truy xuất")
        selected_category = st.selectbox(
            "Danh mục tài liệu",
            options=list(CATEGORY_LABELS.keys()),
            format_func=lambda k: CATEGORY_LABELS[k],
            key="filter_category",
        )

        # Chỉ hiển thị các tệp thuộc danh mục đang chọn
        filtered_files = files_by_cat.get(selected_category, [])
        file_options = ["all"] + filtered_files

        # Tự động reset lựa chọn tệp về "all" nếu tệp cũ không thuộc danh mục mới chọn
        if st.session_state.get("filter_file") not in file_options:
            st.session_state["filter_file"] = "all"

        selected_file = st.selectbox(
            "Lọc theo tệp cụ thể",
            options=file_options,
            format_func=lambda f: "Tất cả các tệp" if f == "all" else f,
            key="filter_file",
        )

        st.divider()
        if st.button("🗑️ Xóa lịch sử hội thoại", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        with st.expander("📂 Tra cứu nhanh Biểu mẫu", expanded=False):
            all_forms = get_cached_drive_links()
            if not all_forms:
                st.caption("Chưa có dữ liệu biểu mẫu.")
            else:
                kw_filter = st.text_input(
                    "Lọc tên / mã biểu mẫu",
                    placeholder="VD: Mẫu số 17, rút học phần, hoãn thi...",
                )
                kw_lower = kw_filter.lower().strip()
                for item in all_forms:
                    searchable = " ".join(
                        [
                            item.get("file_name", ""),
                            item.get("display_name", ""),
                            item.get("form_code", ""),
                            item.get("form_name", ""),
                            item.get("text", ""),
                        ]
                    ).lower()
                    if kw_lower and kw_lower not in searchable:
                        continue
                    label = item.get("display_name") or item["file_name"]
                    st.markdown(f"- [{label}]({item['url']})")

        st.divider()
        render_quota_widget()

    if not stats["exists"]:
        st.warning(
            "⚠️ Cơ sở dữ liệu vector chưa sẵn sàng. Vui lòng chạy `python scripts/build_index.py` trước khi sử dụng."
        )

    if len(st.session_state.messages) <= 1:
        st.markdown("**💡 Gợi ý câu hỏi nhanh:**")
        cols = st.columns(len(SAMPLE_QUESTIONS))
        for idx, q in enumerate(SAMPLE_QUESTIONS):
            if cols[idx].button(q, use_container_width=True):
                st.session_state.pending_prompt = q

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"])

    user_input = st.chat_input("Nhập câu hỏi về quy chế, chuẩn đầu ra, ngành đào tạo hoặc biểu mẫu...")
    prompt = st.session_state.pending_prompt or user_input
    st.session_state.pending_prompt = None

    if prompt:
        history_before = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            rate_limit_msg = _check_session_rate_limit()
            if rate_limit_msg is not None:
                full_answer = rate_limit_msg
                sources = []
                st.markdown(full_answer)
            else:
                try:
                    token_stream, sources, standalone_q = stream_rag(
                        question=prompt,
                        chat_history=history_before,
                        category=selected_category,
                        file_name=selected_file,
                        top_k=config.TOP_K,
                    )
                    if standalone_q != prompt:
                        st.caption(f"🔍 *Câu hỏi đầy đủ ngữ cảnh: {standalone_q}*")
                    full_answer = st.write_stream(token_stream)
                    if _is_not_found_text(full_answer):
                        sources = []
                    render_sources(sources)
                except Exception as exc:
                    full_answer = f"⚠️ Lỗi hệ thống khi xử lý câu hỏi: {exc}"
                    sources = []
                    st.error(full_answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": full_answer, "sources": sources}
        )
        st.rerun()


if __name__ == "__main__":
    main()