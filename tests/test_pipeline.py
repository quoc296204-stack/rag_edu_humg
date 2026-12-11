import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

import config
from src.common import models, quota_tracker
from src.common.models import (
    AllKeysExhaustedError,
    _GeminiKeyRotator,
    get_embeddings,
    get_llm,
)
from src.generation.chain import format_docs
from src.ingestion.cleaner import clean_documents, clean_text
from src.ingestion.dedup import deduplicate_documents
from src.ingestion.splitter import split_documents


def test_clean_text_vietnamese():
    raw = "Trang 1/10\n\nĐiều 1. Quy định chung\nSinh viên phải hoàn-\nthành các học phần bắt buộc.\n   \n\n\n"
    cleaned = clean_text(raw)
    assert "Trang 1/10" not in cleaned
    assert "hoànthành" in cleaned or "hoàn thành" in cleaned
    assert "\n\n\n" not in cleaned


def test_deduplicate_documents():
    d1 = Document(page_content="Điều 5. Chuẩn đầu ra ngoại ngữ bậc 3/6 theo khung năng lực.", metadata={})
    d2 = Document(page_content="Điều 5. Chuẩn đầu ra ngoại ngữ bậc 3/6 theo khung năng lực.", metadata={})
    d3 = Document(page_content="Chương trình đào tạo ngành Khoa học máy tính gồm 135 tín chỉ.", metadata={})

    unique, stats = deduplicate_documents([d1, d2, d3])
    assert len(unique) == 2
    assert stats["exact_duplicates_removed"] == 1


def test_split_and_format():
    content = (
        "Điều 10. Điều kiện xét tốt nghiệp đại học chính quy.\n"
        + ("Sinh viên phải tích lũy đủ số tín chỉ của chương trình đào tạo và đạt chuẩn đầu ra ngoại ngữ. " * 6)
        + "\n\nĐiều 11. Công nhận tốt nghiệp và cấp bằng.\n"
        + ("Hội đồng xét tốt nghiệp căn cứ kết quả học tập và rèn luyện để đề nghị Hiệu trưởng ra quyết định. " * 6)
    )
    docs = clean_documents(
        [
            Document(
                page_content=content,
                metadata={
                    "file_name": "chuan_dau_ra_cntt.pdf",
                    "category": "chuan_dau_ra",
                    "page": 3,
                },
            )
        ]
    )
    chunks = split_documents(docs, chunk_size=300, chunk_overlap=50, save_chunks=False)
    assert len(chunks) >= 2
    formatted = format_docs(chunks[:2])
    assert "chuan_dau_ra_cntt.pdf" in formatted
    assert "trang 3" in formatted.lower()


@pytest.fixture
def isolated_rotation_env(monkeypatch, tmp_path):
    """Cô lập tệp quota_usage.json và bộ xoay key cho từng test."""
    test_quota_file = tmp_path / "quota_usage.json"
    monkeypatch.setattr(quota_tracker, "QUOTA_FILE", test_quota_file)
    monkeypatch.setattr(config, "GEMINI_RETRY_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(config, "GEMINI_KEY_COOLDOWN_SECONDS", 60.0)
    monkeypatch.setattr(config, "GEMINI_MAX_KEY_RETRIES", 4)
    monkeypatch.setenv("GOOGLE_API_KEYS", "FAKE_SECRET_KEY_AAA1,FAKE_SECRET_KEY_BBB2")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(models, "_ROTATOR", _GeminiKeyRotator())
    return test_quota_file


def test_key_rotation_on_429(isolated_rotation_env, monkeypatch):
    """Key 1 dính 429 RESOURCE_EXHAUSTED -> đánh dấu cooldown và xoay sang Key 2 thành công."""
    called_keys: list[str] = []

    def fake_create_llm(self, api_key: str):
        called_keys.append(api_key)
        client = MagicMock()
        if api_key == "FAKE_SECRET_KEY_AAA1":
            client.invoke.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded")
        else:
            client.invoke.return_value = AIMessage(content="Trả lời thành công từ key 2")
        return client

    monkeypatch.setattr(models.RotatingChatGoogleGenerativeAI, "_create_ephemeral_client", fake_create_llm)

    llm = get_llm(temperature=0.0)
    res = llm.invoke("Xin chào")

    assert res.content == "Trả lời thành công từ key 2"
    assert called_keys == ["FAKE_SECRET_KEY_AAA1", "FAKE_SECRET_KEY_BBB2"]

    infos = {item["label"]: item for item in models.get_configured_key_infos()}
    assert infos["key_1_AAA1"]["status"] == "cooldown"
    assert infos["key_2_BBB2"]["status"] == "available"


def test_key_disabled_on_403(isolated_rotation_env, monkeypatch):
    """Key 1 gặp 403 PERMISSION_DENIED -> đánh dấu disabled và không dùng lại ở các lượt sau."""
    called_keys: list[str] = []

    def fake_create_emb(self, api_key: str):
        called_keys.append(api_key)
        client = MagicMock()
        if api_key == "FAKE_SECRET_KEY_AAA1":
            client.embed_query.side_effect = RuntimeError("403 PERMISSION_DENIED: API_KEY_INVALID")
        else:
            client.embed_query.return_value = [0.1, 0.2, 0.3]
        return client

    monkeypatch.setattr(models.RotatingGoogleEmbeddings, "_create_ephemeral_client", fake_create_emb)

    emb = get_embeddings()
    vec1 = emb.embed_query("Quy chế đào tạo")
    vec2 = emb.embed_query("Chuẩn đầu ra")

    assert vec1 == [0.1, 0.2, 0.3]
    assert vec2 == [0.1, 0.2, 0.3]
    assert called_keys == ["FAKE_SECRET_KEY_AAA1", "FAKE_SECRET_KEY_BBB2", "FAKE_SECRET_KEY_BBB2"]

    infos = {item["label"]: item for item in models.get_configured_key_infos()}
    assert infos["key_1_AAA1"]["status"] == "disabled"
    assert infos["key_2_BBB2"]["status"] == "available"


def test_all_keys_exhausted_error(isolated_rotation_env, monkeypatch):
    """Toàn bộ key đều dính 429 hoặc 403 -> ném AllKeysExhaustedError bằng tiếng Việt."""

    def fake_always_429(self, api_key: str):
        client = MagicMock()
        client.invoke.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
        return client

    monkeypatch.setattr(models.RotatingChatGoogleGenerativeAI, "_create_ephemeral_client", fake_always_429)

    llm = get_llm()
    with pytest.raises(AllKeysExhaustedError) as exc_info:
        llm.invoke("Hỏi quy chế")

    assert "Google API Key" in str(exc_info.value)


def test_rpd_counting_and_daily_reset(isolated_rotation_env, monkeypatch):
    """Đếm chính xác RPD theo ngày cho từng nhãn key và tự reset khi sang ngày mới."""
    day_1 = date(2026, 12, 8)
    day_2 = day_1 + timedelta(days=1)

    monkeypatch.setattr(quota_tracker, "_get_today_str", lambda: str(day_1))

    quota_tracker.record_api_call("key_1_AAA1", call_type="llm", count=3)
    quota_tracker.record_api_call("key_2_BBB2", call_type="embedding", count=5)

    status_day_1 = quota_tracker.get_all_keys_quota_status(["key_1_AAA1", "key_2_BBB2"])
    by_label_1 = {k["label"]: k for k in status_day_1["keys"]}
    assert status_day_1["date"] == "2026-12-08"
    assert by_label_1["key_1_AAA1"]["llm_rpd"] == 3
    assert by_label_1["key_2_BBB2"]["embedding_rpd"] == 5

    monkeypatch.setattr(quota_tracker, "_get_today_str", lambda: str(day_2))
    status_day_2 = quota_tracker.get_all_keys_quota_status(["key_1_AAA1", "key_2_BBB2"])
    by_label_2 = {k["label"]: k for k in status_day_2["keys"]}
    assert status_day_2["date"] == "2026-12-09"
    assert by_label_2["key_1_AAA1"]["llm_rpd"] == 0
    assert by_label_2["key_2_BBB2"]["embedding_rpd"] == 0


def test_no_real_api_key_in_quota_file(isolated_rotation_env):
    """Đảm bảo tệp quota_usage.json tuyệt đối không lưu key thật."""
    quota_tracker.sync_key_labels(["key_1_AAA1", "key_2_BBB2"])
    quota_tracker.record_api_call("key_1_AAA1", call_type="llm", count=1)
    quota_tracker.record_rate_limit_hit("key_2_BBB2")

    raw_content = isolated_rotation_env.read_text(encoding="utf-8")
    assert "FAKE_SECRET_KEY_AAA1" not in raw_content
    assert "FAKE_SECRET_KEY_BBB2" not in raw_content
    assert "key_1_AAA1" in raw_content
    assert "key_2_BBB2" in raw_content