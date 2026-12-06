from typing import Iterator
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config
from src.common.models import (
    get_api_keys,
    get_llm,
    get_next_api_key,
    is_rate_limit_error,
    mark_key_rate_limited,
)
from src.common.quota_tracker import record_api_call
from src.generation.prompts import CONDENSE_QUESTION_PROMPT, RAG_PROMPT
from src.retrieval.form_finder import format_form_reply, has_form_intent, search_forms
from src.retrieval.retriever import retrieve_documents


def _invoke_prompt_with_rotation(
    prompt: ChatPromptTemplate,
    payload: dict,
    temperature: float = 0.15,
) -> str:
    """Gọi Gemini với cơ chế tự động xoay vòng API key nếu gặp lỗi 429."""
    keys = get_api_keys()
    last_exc: Exception | None = None

    for _ in range(len(keys)):
        key = get_next_api_key()
        try:
            llm = get_llm(temperature=temperature, api_key=key)
            chain = prompt | llm | StrOutputParser()
            result = chain.invoke(payload)
            record_api_call("llm", count=1)
            return result
        except Exception as exc:
            last_exc = exc
            if is_rate_limit_error(exc):
                mark_key_rate_limited(key)
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Không có API key khả dụng để gọi Gemini.")


def _stream_prompt_with_rotation(
    prompt: ChatPromptTemplate,
    payload: dict,
    temperature: float = 0.15,
) -> Iterator[str]:
    """Stream token từ Gemini, tự đổi sang key kế tiếp nếu lỗi 429 xảy ra trước khi sinh token."""
    keys = get_api_keys()
    last_exc: Exception | None = None

    for _ in range(len(keys)):
        key = get_next_api_key()
        yielded_any = False
        try:
            llm = get_llm(temperature=temperature, api_key=key)
            chain = prompt | llm | StrOutputParser()
            for chunk in chain.stream(payload):
                if not yielded_any:
                    record_api_call("llm", count=1)
                yielded_any = True
                yield chunk
            return
        except Exception as exc:
            last_exc = exc
            if not yielded_any and is_rate_limit_error(exc):
                mark_key_rate_limited(key)
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Không có API key khả dụng để gọi Gemini.")


def _convert_history(chat_history: list[dict] | None) -> list:
    if not chat_history:
        return []
    recent = chat_history[-(config.MAX_HISTORY_TURNS * 2) :]
    messages = []
    for msg in recent:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def contextualize_question(question: str, chat_history: list[dict] | None = None) -> str:
    """Viết lại câu hỏi mơ hồ / nối tiếp thành câu hỏi rõ ý trước khi tìm kiếm."""
    lc_history = _convert_history(chat_history)
    if not lc_history:
        return question

    rewritten = _invoke_prompt_with_rotation(
        prompt=CONDENSE_QUESTION_PROMPT,
        payload={"chat_history": lc_history, "question": question},
        temperature=0.0,
    )
    return rewritten.strip() or question


def _build_citation_tag(meta: dict) -> str:
    """Tạo nhãn trích nguồn chuẩn dạng [tên file - trang/ngành] để LLM gắn vào cuối mỗi ý."""
    file_name = meta.get("file_name", "tai_lieu")
    ten_nganh = meta.get("ten_nganh", "")
    sheet_name = meta.get("sheet_name", "")
    page = meta.get("page", 1)

    if ten_nganh:
        return f"[{file_name} - Ngành {ten_nganh}]"
    if sheet_name:
        return f"[{file_name} - Sheet {sheet_name}]"
    return f"[{file_name} - trang {page}]"


def format_docs(docs: list[Document]) -> str:
    """Định dạng các đoạn ngữ cảnh kèm nhãn nguồn chuẩn [tên file - trang] ở đầu mỗi đoạn."""
    blocks: list[str] = []
    for doc in docs:
        tag = _build_citation_tag(doc.metadata)
        link_chi_tiet = doc.metadata.get("link_chi_tiet", "")
        extra = f" (Link: {link_chi_tiet})" if link_chi_tiet else ""
        blocks.append(f"{tag}{extra} {doc.page_content}")
    return "\n\n".join(blocks)


def extract_sources(docs: list[Document]) -> list[dict]:
    """Trích xuất danh sách nguồn tham khảo không trùng lặp."""
    seen: set[tuple] = set()
    sources: list[dict] = []
    for doc in docs:
        meta = doc.metadata
        key = (
            meta.get("file_name"),
            meta.get("page"),
            meta.get("sheet_name", ""),
            meta.get("ma_nganh", ""),
        )
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "file_name": meta.get("file_name", "Unknown"),
                "category": meta.get("category", ""),
                "page": meta.get("page", 1),
                "sheet_name": meta.get("sheet_name", ""),
                "ten_nganh": meta.get("ten_nganh", ""),
                "ma_nganh": meta.get("ma_nganh", ""),
                "link_chi_tiet": meta.get("link_chi_tiet", ""),
                "section": meta.get("section_hint", ""),
                "snippet": doc.page_content[:300].replace("\n", " ") + "...",
            }
        )
    return sources


def ask_rag(
    question: str,
    chat_history: list[dict] | None = None,
    category: str | None = None,
    file_name: str | None = None,
    top_k: int = config.TOP_K,
) -> dict:
    """Luồng hỏi đáp đồng bộ: Biểu mẫu ngoài RAG -> Viết lại câu hỏi -> Hybrid Search + Rerank -> Gemini."""
    if has_form_intent(question):
        form_matches = search_forms(question, top_k=5)
        if form_matches:
            return {
                "answer": format_form_reply(form_matches),
                "sources": [
                    {
                        "file_name": m["file_name"],
                        "category": "bieu_mau (Google Drive)",
                        "page": 1,
                        "sheet_name": "",
                        "ten_nganh": "",
                        "ma_nganh": "",
                        "link_chi_tiet": m["url"],
                        "section": "",
                        "snippet": f"Liên kết tải trực tiếp: {m['url']}",
                    }
                    for m in form_matches
                ],
                "standalone_query": question,
            }

    standalone_query = contextualize_question(question, chat_history)
    docs = retrieve_documents(
        query=standalone_query,
        top_k=top_k,
        category=category,
        file_name=file_name,
    )

    if not docs:
        return {
            "answer": "Mình chưa tìm thấy trong tài liệu.",
            "sources": [],
            "standalone_query": standalone_query,
        }

    context = format_docs(docs)
    answer = _invoke_prompt_with_rotation(
        prompt=RAG_PROMPT,
        payload={"context": context, "question": standalone_query},
        temperature=0.15,
    )

    return {
        "answer": answer,
        "sources": extract_sources(docs),
        "standalone_query": standalone_query,
    }


def stream_rag(
    question: str,
    chat_history: list[dict] | None = None,
    category: str | None = None,
    file_name: str | None = None,
    top_k: int = config.TOP_K,
) -> tuple[Iterator[str], list[dict], str]:
    """Luồng streaming token từ Gemini cho giao diện Streamlit."""
    if has_form_intent(question):
        form_matches = search_forms(question, top_k=5)
        if form_matches:
            reply = format_form_reply(form_matches)
            sources = [
                {
                    "file_name": m["file_name"],
                    "category": "bieu_mau (Google Drive)",
                    "page": 1,
                    "sheet_name": "",
                    "ten_nganh": "",
                    "ma_nganh": "",
                    "link_chi_tiet": m["url"],
                    "section": "",
                    "snippet": f"Liên kết tải trực tiếp: {m['url']}",
                }
                for m in form_matches
            ]

            def _form_stream():
                yield reply

            return _form_stream(), sources, question

    standalone_query = contextualize_question(question, chat_history)
    docs = retrieve_documents(
        query=standalone_query,
        top_k=top_k,
        category=category,
        file_name=file_name,
    )

    if not docs:
        def _empty_gen():
            yield "Mình chưa tìm thấy trong tài liệu."
        return _empty_gen(), [], standalone_query

    context = format_docs(docs)
    sources = extract_sources(docs)
    token_stream = _stream_prompt_with_rotation(
        prompt=RAG_PROMPT,
        payload={"context": context, "question": standalone_query},
        temperature=0.15,
    )
    return token_stream, sources, standalone_query