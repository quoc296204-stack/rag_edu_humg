import sys
from pathlib import Path
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.generation.chain import stream_rag
from src.ingestion.indexer import build_vector_store, get_collection_stats
from src.ingestion.loader import load_all_documents
from src.ingestion.splitter import split_documents
from src.retrieval.form_finder import load_drive_links
from src.retrieval.retriever import reset_retriever_cache

st.set_page_config(
    page_title="RAG-Edu | Trợ lý Quy chế, Chuẩn đầu ra & Chương trình đào tạo",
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


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Xin chào! Tôi là **Trợ lý Tư vấn Đào tạo RAG-Edu**.\n\n"
                    "Bạn có thể hỏi tôi về **quy chế đào tạo**, **chuẩn đầu ra**, **thông tin tuyển sinh & chương trình đào tạo các ngành**, "
                    "hoặc tra cứu nhanh **biểu mẫu hành chính & hướng dẫn điền đơn**."
                ),
                "sources": [],
            }
        ]
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def render_sources(sources: list[dict]):
    if not sources:
        return
    with st.expander(f"🔎 Xem {len(sources)} nguồn tài liệu trích dẫn", expanded=False):
        for idx, src in enumerate(sources, start=1):
            if src.get("ten_nganh"):
                loc_text = f"Ngành: **{src['ten_nganh']}** (`{src['ma_nganh']}`)"
            elif src.get("sheet_name"):
                loc_text = f"Sheet: `{src['sheet_name']}`"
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


def render_admin_tab(stats: dict):
    st.subheader("📊 Trạng thái Cơ sở dữ liệu Vector (ChromaDB)")
    col1, col2, col3 = st.columns(3)
    col1.metric("Trạng thái Index", "Sẵn sàng" if stats["exists"] else "Chưa khởi tạo")
    col2.metric("Tổng số Chunks", stats["total_chunks"])
    col3.metric("Số tệp đã lập chỉ mục", len(stats["files"]))

    if stats["by_category"]:
        st.markdown("**Phân bố theo danh mục tài liệu:**")
        st.json(stats["by_category"])

    if stats["files"]:
        st.markdown("**Danh sách tệp trong Vector Store:**")
        for f_name in stats["files"]:
            st.markdown(f"- `{f_name}`")

    st.divider()
    st.subheader("🔄 Cập nhật / Xây dựng lại Vector Index")
    st.info(
        "Chạy pipeline tiền xử lý thuần Python (không dùng LLM) và nhúng vector bằng Gemini Embeddings "
        "từ `data/raw/chuan_dau_ra`, `data/raw/chuong_trinh` và `data/raw/quy_che`."
    )
    if st.button("🚀 Chạy Pipeline Ingestion & Re-index toàn bộ", type="primary"):
        with st.status("Đang xử lý dữ liệu...", expanded=True) as status:
            st.write("1️⃣ Đang đọc và làm sạch tài liệu từ `data/raw/`...")
            docs = load_all_documents(save_processed=True)
            st.write(f"   -> Đã trích xuất {len(docs)} trang/bản ghi sạch.")

            if not docs:
                status.update(label="Không tìm thấy tài liệu trong data/raw/!", state="error")
                return

            st.write("2️⃣ Đang phân mảnh (chunking) và khử trùng lặp...")
            chunks = split_documents(docs, run_dedup=True, save_chunks=True)
            st.write(f"   -> Tạo thành công {len(chunks)} chunks duy nhất.")

            st.write("3️⃣ Đang tạo Vector Embedding (Gemini) và lưu vào ChromaDB...")
            build_vector_store(chunks, reset=True)
            reset_retriever_cache()
            status.update(label="✅ Hoàn tất cập nhật cơ sở dữ liệu & làm mới bộ nhớ đệm BM25!", state="complete")
        st.rerun()


def main():
    init_state()
    stats = get_collection_stats()

    with st.sidebar:
        st.title("🎓 RAG-Edu")
        st.caption(f"LLM: `{config.GEMINI_LLM_MODEL}`")
        st.caption(f"Embed: `{config.GEMINI_EMBEDDING_MODEL}`")
        st.caption(f"Retrieval: `Hybrid (Vector + BM25) → Rerank`")
        st.divider()

        st.subheader("⚙️ Bộ lọc truy xuất")
        selected_category = st.selectbox(
            "Danh mục tài liệu",
            options=list(CATEGORY_LABELS.keys()),
            format_func=lambda k: CATEGORY_LABELS[k],
        )

        file_options = ["all"] + stats.get("files", [])
        selected_file = st.selectbox(
            "Lọc theo tệp cụ thể",
            options=file_options,
            format_func=lambda f: "Tất cả các tệp" if f == "all" else f,
        )

        top_k = st.slider(
            "Số đoạn ngữ cảnh sau Rerank (Top-K)",
            min_value=2,
            max_value=8,
            value=config.TOP_K,
        )

        st.divider()
        if st.button("🗑️ Xóa lịch sử hội thoại", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        with st.expander("📂 Tra cứu nhanh Biểu mẫu", expanded=False):
            all_forms = load_drive_links()
            if not all_forms:
                st.caption("Chưa có dữ liệu trong `bieu_mau_humg_rag.jsonl` hoặc `drive_links.csv`.")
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

    tab_chat, tab_admin = st.tabs(["💬 Hỏi đáp Học vụ", "🗂️ Quản trị Dữ liệu & Index"])

    with tab_admin:
        render_admin_tab(stats)

    with tab_chat:
        if not stats["exists"]:
            st.warning(
                "⚠️ Cơ sở dữ liệu vector chưa được tạo. Hãy chuyển sang tab **Quản trị Dữ liệu & Index** "
                "hoặc chạy `python scripts/build_index.py`."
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
                try:
                    token_stream, sources, standalone_q = stream_rag(
                        question=prompt,
                        chat_history=history_before,
                        category=selected_category,
                        file_name=selected_file,
                        top_k=top_k,
                    )
                    if standalone_q != prompt:
                        st.caption(f"🔍 *Câu hỏi đầy đủ ngữ cảnh: {standalone_q}*")
                    full_answer = st.write_stream(token_stream)
                    render_sources(sources)
                except Exception as exc:
                    full_answer = f"⚠️ Lỗi hệ thống khi xử lý câu hỏi: `{exc}`"
                    sources = []
                    st.error(full_answer)

            st.session_state.messages.append(
                {"role": "assistant", "content": full_answer, "sources": sources}
            )


if __name__ == "__main__":
    main()