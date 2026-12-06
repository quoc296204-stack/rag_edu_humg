import os
import threading
import time
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import config
from src.common.quota_tracker import record_api_call, record_rate_limit_hit


class _GeminiKeyRotator:
    """Bộ xoay vòng API Key Gemini an toàn đa luồng, tự né key đang dính giới hạn 429."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._index = 0
        self._cooldown_until: dict[str, float] = {}

    def get_keys(self) -> list[str]:
        raw_keys = os.getenv("GOOGLE_API_KEYS", "")
        keys = [k.strip() for k in raw_keys.split(",") if k.strip()]

        primary = os.getenv("GOOGLE_API_KEY", "").strip()
        if primary and primary not in keys:
            keys.insert(0, primary)

        if not keys and getattr(config, "GOOGLE_API_KEYS", None):
            for k in config.GOOGLE_API_KEYS:
                if k and k not in keys:
                    keys.append(k)

        if not keys:
            raise EnvironmentError(
                "Thiếu biến môi trường GOOGLE_API_KEY hoặc GOOGLE_API_KEYS trong file .env"
            )
        return keys

    def next_key(self) -> str:
        keys = self.get_keys()
        now = time.monotonic()
        with self._lock:
            n = len(keys)
            for offset in range(n):
                idx = (self._index + offset) % n
                candidate = keys[idx]
                if self._cooldown_until.get(candidate, 0.0) <= now:
                    self._index = (idx + 1) % n
                    return candidate

            # Nếu tất cả key đều đang trong thời gian chờ 429, chọn key sắp hồi phục sớm nhất
            best_idx = min(
                range(n),
                key=lambda i: self._cooldown_until.get(keys[i], 0.0),
            )
            self._index = (best_idx + 1) % n
            return keys[best_idx]

    def mark_rate_limited(self, api_key: str, cooldown_seconds: float = 65.0) -> None:
        with self._lock:
            self._cooldown_until[api_key] = time.monotonic() + cooldown_seconds

    def all_keys_cooling_down(self) -> float:
        """Trả về số giây còn lại cho tới khi có ít nhất 1 key sẵn sàng (0 nếu đã có key dùng được)."""
        keys = self.get_keys()
        now = time.monotonic()
        with self._lock:
            waits = [max(0.0, self._cooldown_until.get(k, 0.0) - now) for k in keys]
        return min(waits) if waits else 0.0


class _TrackedGoogleEmbeddings(GoogleGenerativeAIEmbeddings):
    """Bọc GoogleGenerativeAIEmbeddings để tự động ghi nhận số batch/query gọi API."""

    def embed_documents(self, texts: list[str], **kwargs) -> list[list[float]]:
        result = super().embed_documents(texts, **kwargs)
        record_api_call("embedding", count=1)
        return result

    def embed_query(self, text: str, **kwargs) -> list[float]:
        result = super().embed_query(text, **kwargs)
        record_api_call("embedding", count=1)
        return result


_ROTATOR = _GeminiKeyRotator()


def is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def get_api_keys() -> list[str]:
    """Trả về toàn bộ danh sách API key Gemini khả dụng."""
    return _ROTATOR.get_keys()


def get_next_api_key() -> str:
    """Lấy API key khỏe mạnh tiếp theo theo cơ chế xoay vòng."""
    return _ROTATOR.next_key()


def mark_key_rate_limited(api_key: str, cooldown_seconds: float = 65.0) -> None:
    """Đánh dấu một API key tạm nghỉ khi gặp lỗi 429."""
    _ROTATOR.mark_rate_limited(api_key, cooldown_seconds=cooldown_seconds)
    record_rate_limit_hit()


def get_wait_seconds_if_all_limited() -> float:
    """Số giây cần chờ nếu toàn bộ key đều đang chạm giới hạn RPM."""
    return _ROTATOR.all_keys_cooling_down()


def get_embeddings(api_key: str | None = None) -> GoogleGenerativeAIEmbeddings:
    """Khởi tạo mô hình Embedding của Google Gemini (tự xoay vòng key nếu không truyền api_key)."""
    resolved_key = api_key.strip() if (api_key and api_key.strip()) else get_next_api_key()
    return _TrackedGoogleEmbeddings(
        model=config.GEMINI_EMBEDDING_MODEL,
        task_type="retrieval_document",
        google_api_key=resolved_key,
    )


def get_llm(temperature: float = 0.15, api_key: str | None = None) -> ChatGoogleGenerativeAI:
    """Khởi tạo mô hình Chat Gemini (chỉ dùng cho tầng Generation, tự xoay vòng key)."""
    resolved_key = api_key.strip() if (api_key and api_key.strip()) else get_next_api_key()
    return ChatGoogleGenerativeAI(
        model=config.GEMINI_LLM_MODEL,
        temperature=temperature,
        max_retries=1,
        google_api_key=resolved_key,
    )