import difflib
import logging
import re
import unicodedata
from typing import Iterator
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config
from src.common.models import get_llm
from src.generation.prompts import CONDENSE_QUESTION_PROMPT, RAG_PROMPT
from src.retrieval.form_finder import format_form_reply, has_form_intent, search_forms
from src.retrieval.retriever import retrieve_documents

logger = logging.getLogger("rag_edu.chain")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

MAX_QUESTION_CHARS = 300

# 1. Các câu chào hỏi / xã giao thuần túy (0 LLM, 0 ChromaDB)
_GREETING_PHRASES: set[str] = {
    "hi", "hello", "hey", "alo", "xin chao", "chao", "chao ban", "chao ad",
    "chao bot", "chao tro ly", "ban la ai", "ban ten gi", "ban ten la gi",
    "ban lam duoc gi", "giup minh voi", "ho tro minh voi", "ok", "oke", "okay",
    "cam on", "cam on ban", "thank", "thanks", "thank you", "bye", "tam biet",
}

# 2. Từ điển mở rộng từ viết tắt học vụ phổ biến tại HUMG
_HUMG_ABBREVIATIONS: dict[str, str] = {
    "hk": "học kỳ",
    "hk1": "học kỳ 1",
    "hk2": "học kỳ 2",
    "hk3": "học kỳ 3",
    "cdr": "chuẩn đầu ra",
    "cđr": "chuẩn đầu ra",
    "ctdt": "chương trình đào tạo",
    "ctđt": "chương trình đào tạo",
    "drl": "điểm rèn luyện",
    "đrl": "điểm rèn luyện",
    "dktc": "đăng ký tín chỉ",
    "đktc": "đăng ký tín chỉ",
    "klt": "khóa luận tốt nghiệp",
    "kltn": "khóa luận tốt nghiệp",
    "tttn": "thực tập tốt nghiệp",
    "cntt": "công nghệ thông tin",
    "ktpm": "kỹ thuật phần mềm",
    "httt": "hệ thống thông tin",
    "khmt": "khoa học máy tính",
    "attt": "an toàn thông tin",
    "qtkd": "quản trị kinh doanh",
    "ktdt": "kỹ thuật điện tử",
    "ktđt": "kỹ thuật điện tử",
    "dkxt": "đăng ký xét tuyển",
    "đkxt": "đăng ký xét tuyển",
    "ptxt": "phương thức xét tuyển",
    "thpt": "trung học phổ thông",
    "qcdt": "quy chế đào tạo",
    "qcđt": "quy chế đào tạo",
    "hp": "học phần",
    "tc": "tín chỉ",
    "sv": "sinh viên",
    "gv": "giảng viên",
    "cvht": "cố vấn học tập",
    "pdt": "phòng đào tạo",
    "pđt": "phòng đào tạo",
    "ctsv": "công tác sinh viên",
    "bgh": "ban giám hiệu",
    "bhyt": "bảo hiểm y tế",
    "ktx": "ký túc xá",
    "hbkkht": "học bổng khuyến khích học tập",
    "cpa": "điểm trung bình tích lũy",
    "gpa": "điểm trung bình học kỳ",
    "clc": "chất lượng cao",
    "ncs": "nghiên cứu sinh",
}

# 3. Từ khóa học vụ cốt lõi viết liền không dấu để khôi phục khi gõ dính / sai nhẹ
_FUZZY_CORE_TERMS: dict[str, str] = {
    "quyche": "quy chế",
    "hocphi": "học phí",
    "diemchuan": "điểm chuẩn",
    "xettuyen": "xét tuyển",
    "totnghiep": "tốt nghiệp",
    "hocbong": "học bổng",
    "bieumau": "biểu mẫu",
    "chuandaura": "chuẩn đầu ra",
    "chuongtrinh": "chương trình",
    "daotao": "đào tạo",
    "tuyensinh": "tuyển sinh",
    "hocphan": "học phần",
    "tinchi": "tín chỉ",
    "canhbao": "cảnh báo",
    "thoihoc": "thôi học",
    "baoluu": "bảo lưu",
    "phuckhao": "phúc khảo",
    "miengiam": "miễn giảm",
    "ngoaingu": "ngoại ngữ",
}

# 4. Từ đơn học vụ hợp lệ khi người dùng gõ ngắn gọn 1 từ
_VALID_SINGLE_ACADEMIC_WORDS: set[str] = {
    "điểm", "thi", "lịch", "ngành", "khoa", "viện", "trường",
    "bằng", "thẻ", "lớp", "môn", "học", "phí", "đơn", "mẫu", "tải", "xem",
}

# 5. Danh sách thuật ngữ / chứng chỉ tiếng Anh thường gặp trong tài liệu HUMG
_VALID_ACADEMIC_LOANWORDS: set[str] = {
    "humg", "toeic", "ielts", "vstep", "aptis", "toefl", "cambridge",
    "it", "ai", "iot", "cad", "cam", "cnc", "gis", "bim", "logistics",
    "marketing", "finance", "fintech", "data", "software", "computer",
    "science", "engineering", "english", "online", "offline", "web",
    "app", "pdf", "word", "excel", "drive", "link", "form", "file",
    "mail", "email", "portal", "edusoft",
}

# 6. Từ đệm cảm thán / teencode / chuỗi gõ phím vô nghĩa (chỉ áp cho token không dấu)
_TEENCODE_OR_NOISE: set[str] = {
    "hehe", "haha", "hihi", "huhu", "hoho", "kkk", "kkkk", "hic", "hix",
    "ahihi", "uhm", "umm", "uh", "um", "ah", "oh", "eh", "hm", "hmm",
    "haiz", "haizz", "zzz", "lol", "lmao", "bruh", "wtf", "asdf",
    "asdfgh", "qwerty", "zxcv", "zxcvbn", "test", "testing", "abc", "xyz",
    "bla", "blabla",
}

_LAUGH_OR_FILLER_PATTERN = re.compile(r"^(?:ha|he|hi|ho|hu|ka|ke|kh|ah|ih|oh|uh){2,}[a-z]*$")
_ACADEMIC_CODE_PATTERN = re.compile(r"^(?:hk\d?|[a-z]{1,4}\d{2,7}|\d{7,10})$")
_VI_SYLLABLE_PATTERN = re.compile(
    r"^(?:ngh|ng|nh|ch|gh|kh|ph|qu|th|tr|b|c|d|g|h|k|l|m|n|p|r|s|t|v|x)?[aeiouy]{1,3}(?:ch|ng|nh|c|m|n|p|t)?$"
)

# Dấu hiệu câu hỏi nối tiếp cần ngữ cảnh lịch sử trò chuyện
_FOLLOWUP_CUE_TOKENS: set[str] = {
    "này", "đó", "kia", "ấy", "trên", "vậy", "thế", "còn", "nó", "họ",
}


def _strip_accents_basic(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def _is_filler_token(tok: str) -> bool:
    """Chỉ coi là tiếng cười/filler khi token KHÔNG có dấu (hè/mã/mở/nợ có dấu là từ thật)."""
    if tok != _strip_accents_basic(tok):
        return False
    return tok in _TEENCODE_OR_NOISE or bool(_LAUGH_OR_FILLER_PATTERN.match(tok))


def _is_valid_vi_token(token: str) -> bool:
    """Kiểm tra một token có phải là âm tiết tiếng Việt hợp lệ, mã học phần/ngành hoặc thuật ngữ chuyên ngành."""
    low = token.lower().strip()
    if not low:
        return False

    if _is_filler_token(low):
        return False

    ascii_tok = _strip_accents_basic(low)
    if low in _VALID_ACADEMIC_LOANWORDS or ascii_tok in _VALID_ACADEMIC_LOANWORDS:
        return True
    if _ACADEMIC_CODE_PATTERN.match(ascii_tok):
        return True

    if len(low) == 1:
        return low in {"ý", "ở", "ổ", "ủ", "à", "ạ", "ỷ"}

    # Tiếng Việt chuẩn không dùng f, j, w, z
    if re.search(r"[fjwz]", ascii_tok):
        return False

    return bool(_VI_SYLLABLE_PATTERN.match(ascii_tok))


def _prepare_user_query(question: str) -> tuple[bool, str]:
    """
    Bộ lọc & chuẩn hóa đầu vào (0 LLM, 0 ChromaDB):
    - Giới hạn độ dài tối đa MAX_QUESTION_CHARS ký tự.
    - Nén ký tự lặp quá mức ("họccc phí" -> "học phí", "xaxxx" -> "xax").
    - Mở rộng từ viết tắt học vụ HUMG ("hk", "cđr", "cntt"...).
    - Khôi phục từ khóa cốt lõi bị gõ dính ("quyche" -> "quy chế").
    - Chặn câu xã giao thuần túy hoặc chuỗi gõ bừa/vô nghĩa trước khi truy vấn RAG.
    """
    raw = unicodedata.normalize("NFC", question or "").strip()
    if not raw:
        logger.info("query='' | blocked_by=empty_input")
        return (
            False,
            "Bạn vui lòng nhập câu hỏi về quy chế đào tạo, chuẩn đầu ra, ngành tuyển sinh hoặc tên biểu mẫu cần tìm nhé!",
        )

    if len(raw) > MAX_QUESTION_CHARS:
        logger.info("query_len=%d | blocked_by=max_length", len(raw))
        return (
            False,
            f"Câu hỏi hơi dài (tối đa {MAX_QUESTION_CHARS} ký tự). Bạn vui lòng rút gọn và hỏi một ý cụ thể nhé!",
        )

    cleaned = re.sub(
        r"[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
        " ",
        raw.lower(),
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        logger.info("query=%r | blocked_by=punctuation_only", raw)
        return (
            False,
            "Câu hỏi của bạn chưa có nội dung rõ ràng. Bạn vui lòng nhập câu hỏi cụ thể về quy chế đào tạo, chuẩn đầu ra, ngành học hoặc biểu mẫu cần tìm nhé!",
        )

    ascii_norm = _strip_accents_basic(cleaned)
    if cleaned in _GREETING_PHRASES or ascii_norm in _GREETING_PHRASES:
        logger.info("query=%r | blocked_by=greeting", raw)
        return (
            False,
            "Chào bạn! Mình là **Trợ lý Tư vấn Đào tạo RAG-Edu-HUMG**. "
            "Bạn có thể hỏi mình về **quy chế đào tạo, chuẩn đầu ra, thông tin tuyển sinh, chương trình đào tạo các ngành** "
            "hoặc tra cứu nhanh **biểu mẫu hành chính** nhé!",
        )

    raw_tokens = cleaned.split()
    expanded_words: list[str] = []
    valid_token_count = 0
    has_expanded_abbrev = False

    for tok in raw_tokens:
        # Bước 1: Nén ký tự lặp >= 3 lần ("họccc" -> "học", "xaxxx" -> "xax")
        dedup_tok = re.sub(r"(.)\1{2,}", r"\1", tok)

        # Bước 2: Mở rộng từ viết tắt học vụ HUMG
        if dedup_tok in _HUMG_ABBREVIATIONS:
            expanded_words.extend(_HUMG_ABBREVIATIONS[dedup_tok].split())
            valid_token_count += 1
            has_expanded_abbrev = True
            continue

        # Bước 3: Kiểm tra tính hợp lệ ngữ âm / mã học vụ
        if _is_valid_vi_token(dedup_tok):
            expanded_words.append(dedup_tok)
            valid_token_count += 1
            continue

        # Bước 4: Khôi phục từ khóa cốt lõi nếu người dùng gõ dính (VD: "quyche", "hocphi")
        if len(dedup_tok) >= 5:
            matches = difflib.get_close_matches(
                _strip_accents_basic(dedup_tok),
                _FUZZY_CORE_TERMS.keys(),
                n=1,
                cutoff=0.84,
            )
            if matches:
                expanded_words.extend(_FUZZY_CORE_TERMS[matches[0]].split())
                valid_token_count += 1
                has_expanded_abbrev = True
                continue

        expanded_words.append(dedup_tok)

    # Chặn trường hợp lặp nhiều từ giống hệt nhau (VD: "na na na", "test test")
    if len(raw_tokens) >= 2 and len(set(expanded_words)) == 1:
        logger.info("query=%r | blocked_by=repeated_tokens", raw)
        return (
            False,
            "Câu hỏi của bạn chưa rõ nội dung học vụ. Bạn vui lòng nhập câu hỏi cụ thể về quy chế đào tạo, chuẩn đầu ra, ngành tuyển sinh hoặc tên biểu mẫu cần tìm nhé!",
        )

    # Đánh giá độ hợp lệ toàn câu
    if len(raw_tokens) == 1 and not has_expanded_abbrev:
        only_tok = expanded_words[0]
        ascii_only = _strip_accents_basic(only_tok)
        is_single_ok = (
            only_tok in _VALID_SINGLE_ACADEMIC_WORDS
            or only_tok in _VALID_ACADEMIC_LOANWORDS
            or ascii_only in _VALID_ACADEMIC_LOANWORDS
            or bool(_ACADEMIC_CODE_PATTERN.match(ascii_only))
        )
        if not is_single_ok:
            logger.info("query=%r | blocked_by=single_invalid_token", raw)
            return (
                False,
                "Câu hỏi của bạn chưa rõ nội dung học vụ. Bạn vui lòng nhập câu hỏi cụ thể về quy chế đào tạo, chuẩn đầu ra, ngành tuyển sinh hoặc tên biểu mẫu cần tìm nhé!",
            )

    valid_ratio = valid_token_count / len(raw_tokens)
    if valid_ratio < 0.5:
        logger.info("query=%r | blocked_by=low_valid_ratio(%.2f)", raw, valid_ratio)
        return (
            False,
            "Câu hỏi của bạn chưa rõ nội dung học vụ. Bạn vui lòng nhập câu hỏi cụ thể về quy chế đào tạo, chuẩn đầu ra, ngành tuyển sinh hoặc tên biểu mẫu cần tìm nhé!",
        )

    normalized_query = " ".join(expanded_words)
    return True, normalized_query


def _needs_contextualization(processed_text: str) -> bool:
    """Chỉ gọi LLM viết lại câu hỏi khi câu hỏi ngắn hoặc có từ chỉ định nối tiếp lượt trước."""
    tokens = processed_text.split()
    if len(tokens) <= 7:
        return True
    return any(tok in _FOLLOWUP_CUE_TOKENS for tok in tokens)


def _is_not_found_answer(answer: str) -> bool:
    """Kiểm tra câu trả lời có thuộc nhóm không tìm thấy trong tài liệu hay không."""
    norm = unicodedata.normalize("NFC", answer or "").strip().lower().rstrip(".")
    return (
        not norm
        or norm == "mình chưa tìm thấy trong tài liệu"
        or norm.startswith("mình chưa tìm thấy trong tài liệu")
    )


def _is_non_paged_file(meta: dict) -> bool:
    ext = (meta.get("file_ext") or "").lower()
    fname = (meta.get("file_name") or "").lower()
    return ext in {".txt", ".md", ".docx"} or fname.endswith((".txt", ".md", ".docx"))


def _invoke_prompt_with_rotation(
    prompt: ChatPromptTemplate,
    payload: dict,
    temperature: float = 0.15,
) -> str:
    """Gọi Gemini thông qua get_llm() đã tích hợp sẵn xoay vòng key và retry."""
    llm = get_llm(temperature=temperature)
    chain = prompt | llm | StrOutputParser()
    return chain.invoke(payload)


def _stream_prompt_with_rotation(
    prompt: ChatPromptTemplate,
    payload: dict,
    temperature: float = 0.15,
) -> Iterator[str]:
    """Stream token từ Gemini thông qua get_llm() đã tích hợp sẵn xoay vòng key."""
    llm = get_llm(temperature=temperature)
    chain = prompt | llm | StrOutputParser()
    yield from chain.stream(payload)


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
    is_valid, processed_text = _prepare_user_query(question)
    if not is_valid:
        return question

    lc_history = _convert_history(chat_history)
    if not lc_history or not _needs_contextualization(processed_text):
        return processed_text

    rewritten = _invoke_prompt_with_rotation(
        prompt=CONDENSE_QUESTION_PROMPT,
        payload={"chat_history": lc_history, "question": processed_text},
        temperature=0.0,
    )
    return rewritten.strip() or processed_text


def _build_citation_tag(meta: dict) -> str:
    """Tạo nhãn trích nguồn chuẩn dạng [tên file - trang/ngành/mục] để LLM gắn vào cuối mỗi ý."""
    file_name = meta.get("file_name", "tai_lieu")
    ten_nganh = meta.get("ten_nganh", "")
    sheet_name = meta.get("sheet_name", "")
    section_hint = (meta.get("section_hint") or "").strip()
    page = meta.get("page", 1)

    if ten_nganh:
        return f"[{file_name} - Ngành {ten_nganh}]"
    if sheet_name:
        return f"[{file_name} - Sheet {sheet_name}]"
    if _is_non_paged_file(meta):
        if section_hint:
            short_sec = section_hint[:60].rstrip(" -:")
            return f"[{file_name} - {short_sec}]"
        return f"[{file_name}]"
    return f"[{file_name} - trang {page}]"


def format_docs(docs: list[Document]) -> str:
    """Định dạng các đoạn ngữ cảnh kèm nhãn nguồn chuẩn ở đầu mỗi đoạn."""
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
        non_paged = _is_non_paged_file(meta)
        section_hint = (meta.get("section_hint") or "").strip()
        key = (
            meta.get("file_name"),
            section_hint if non_paged else meta.get("page"),
            meta.get("sheet_name", ""),
            meta.get("ma_nganh", ""),
        )
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "file_name": meta.get("file_name", "Unknown"),
                "file_ext": meta.get("file_ext", ""),
                "category": meta.get("category", ""),
                "page": None if non_paged else meta.get("page", 1),
                "sheet_name": meta.get("sheet_name", ""),
                "ten_nganh": meta.get("ten_nganh", ""),
                "ma_nganh": meta.get("ma_nganh", ""),
                "link_chi_tiet": meta.get("link_chi_tiet", ""),
                "section": section_hint,
                "snippet": doc.page_content[:300].replace("\n", " ") + "...",
            }
        )
    return sources


def _prepare_rag_execution(
    question: str,
    chat_history: list[dict] | None = None,
    category: str | None = None,
    file_name: str | None = None,
    top_k: int = config.TOP_K,
) -> dict:
    """
    Hàm điều phối dùng chung cho cả ask_rag và stream_rag:
    1. Kiểm tra & chuẩn hóa câu hỏi đầu vào
    2. Định tuyến biểu mẫu ngoài RAG (nếu khớp)
    3. Viết lại câu hỏi theo ngữ cảnh & truy xuất Hybrid Search + Rerank
    """
    is_valid, processed_text = _prepare_user_query(question)
    if not is_valid:
        return {
            "direct_answer": processed_text,
            "sources": [],
            "standalone_query": question,
            "context": None,
        }

    if has_form_intent(processed_text):
        form_matches = search_forms(processed_text, top_k=5)
        if form_matches:
            logger.info("query=%r | routed_to=form_finder(%d)", processed_text, len(form_matches))
            return {
                "direct_answer": format_form_reply(form_matches),
                "sources": [
                    {
                        "file_name": m["file_name"],
                        "file_ext": "",
                        "category": "bieu_mau (Google Drive)",
                        "page": None,
                        "sheet_name": "",
                        "ten_nganh": "",
                        "ma_nganh": "",
                        "link_chi_tiet": m["url"],
                        "section": "",
                        "snippet": f"Liên kết tải trực tiếp: {m['url']}",
                    }
                    for m in form_matches
                ],
                "standalone_query": processed_text,
                "context": None,
            }

    standalone_query = contextualize_question(processed_text, chat_history)
    docs = retrieve_documents(
        query=standalone_query,
        top_k=top_k,
        category=category,
        file_name=file_name,
    )

    if not docs:
        return {
            "direct_answer": "Mình chưa tìm thấy trong tài liệu.",
            "sources": [],
            "standalone_query": standalone_query,
            "context": None,
        }

    return {
        "direct_answer": None,
        "sources": extract_sources(docs),
        "standalone_query": standalone_query,
        "context": format_docs(docs),
    }


def ask_rag(
    question: str,
    chat_history: list[dict] | None = None,
    category: str | None = None,
    file_name: str | None = None,
    top_k: int = config.TOP_K,
) -> dict:
    """Luồng hỏi đáp đồng bộ."""
    prepared = _prepare_rag_execution(
        question=question,
        chat_history=chat_history,
        category=category,
        file_name=file_name,
        top_k=top_k,
    )
    if prepared["direct_answer"] is not None:
        return {
            "answer": prepared["direct_answer"],
            "sources": prepared["sources"],
            "standalone_query": prepared["standalone_query"],
        }

    answer = _invoke_prompt_with_rotation(
        prompt=RAG_PROMPT,
        payload={"context": prepared["context"], "question": prepared["standalone_query"]},
        temperature=0.15,
    )
    sources = [] if _is_not_found_answer(answer) else prepared["sources"]
    return {
        "answer": answer,
        "sources": sources,
        "standalone_query": prepared["standalone_query"],
    }


def stream_rag(
    question: str,
    chat_history: list[dict] | None = None,
    category: str | None = None,
    file_name: str | None = None,
    top_k: int = config.TOP_K,
) -> tuple[Iterator[str], list[dict], str]:
    """Luồng streaming token từ Gemini cho giao diện Streamlit."""
    prepared = _prepare_rag_execution(
        question=question,
        chat_history=chat_history,
        category=category,
        file_name=file_name,
        top_k=top_k,
    )
    if prepared["direct_answer"] is not None:
        direct_text = prepared["direct_answer"]

        def _direct_stream() -> Iterator[str]:
            yield direct_text

        return _direct_stream(), prepared["sources"], prepared["standalone_query"]

    sources_ref = prepared["sources"]
    raw_stream = _stream_prompt_with_rotation(
        prompt=RAG_PROMPT,
        payload={"context": prepared["context"], "question": prepared["standalone_query"]},
        temperature=0.15,
    )

    def _guarded_stream() -> Iterator[str]:
        collected: list[str] = []
        for chunk in raw_stream:
            collected.append(chunk)
            yield chunk
        full_answer = "".join(collected)
        if _is_not_found_answer(full_answer):
            sources_ref.clear()

    return _guarded_stream(), sources_ref, prepared["standalone_query"]