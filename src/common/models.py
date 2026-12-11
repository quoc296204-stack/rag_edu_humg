import logging
import os
import threading
import time
from typing import Any, Iterator

from langchain_core.language_models.base import LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import config
from src.common.quota_tracker import (
    record_api_call,
    record_key_disabled,
    record_rate_limit_hit,
    sync_key_labels,
)

logger = logging.getLogger("rag_edu.models")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

KEY_STATUS_AVAILABLE = "available"
KEY_STATUS_COOLDOWN = "cooldown"
KEY_STATUS_DISABLED = "disabled"

_CLIENT_POOL_LOCK = threading.Lock()
_CLIENT_POOL: dict[tuple[Any, ...], Any] = {}


def _purge_clients_for_key(api_key: str) -> None:
    """Xóa ngay mọi client đang giữ tham chiếu tới api_key vừa bị cooldown/disabled."""
    with _CLIENT_POOL_LOCK:
        stale_keys = [k for k in _CLIENT_POOL if len(k) > 1 and k[1] == api_key]
        for k in stale_keys:
            del _CLIENT_POOL[k]


class AllKeysExhaustedError(RuntimeError):
    """Ngoại lệ khi toàn bộ Google API Key đều đang cooldown hoặc bị vô hiệu hóa."""

    def __init__(self, message: str, wait_seconds: float = 0.0) -> None:
        super().__init__(message)
        self.wait_seconds = max(0.0, float(wait_seconds))


def make_key_label(index: int, api_key: str) -> str:
    """Tạo nhãn an toàn cho API key (chỉ giữ số thứ tự và tối đa 4 ký tự cuối)."""
    clean = api_key.strip()
    if len(clean) >= 8:
        return f"key_{index + 1}_{clean[-4:]}"
    return f"key_{index + 1}"


def parse_configured_api_keys() -> list[str]:
    """Đọc danh sách GOOGLE_API_KEYS (hoặc fallback sang GOOGLE_API_KEY), loại rỗng & trùng lặp."""
    raw_multi = os.getenv("GOOGLE_API_KEYS", "")
    candidates: list[str] = []

    if raw_multi.strip():
        candidates.extend(raw_multi.split(","))
    else:
        raw_single = os.getenv("GOOGLE_API_KEY", "")
        if raw_single.strip():
            candidates.append(raw_single)

    if not candidates and getattr(config, "GOOGLE_API_KEYS", None):
        candidates.extend(config.GOOGLE_API_KEYS)

    unique_keys: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        cleaned = item.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        unique_keys.append(cleaned)

    if not unique_keys:
        raise EnvironmentError(
            "Không tìm thấy Google API Key hợp lệ. "
            "Vui lòng cấu hình biến GOOGLE_API_KEYS (hoặc GOOGLE_API_KEY) trong tệp .env."
        )
    return unique_keys


def is_rate_limit_error(exc: Exception) -> bool:
    """Nhận diện lỗi vượt hạn mức 429 / RESOURCE_EXHAUSTED."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code == 429:
        return True
    msg = str(exc).upper()
    return (
        "429" in msg
        or "RESOURCE_EXHAUSTED" in msg
        or "RATE LIMIT" in msg
        or "QUOTA EXCEEDED" in msg
    )


def is_auth_error(exc: Exception) -> bool:
    """Nhận diện lỗi khóa không hợp lệ / bị từ chối quyền 401 / 403."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (401, 403):
        return True
    msg = str(exc).upper()
    return (
        "401" in msg
        or "403" in msg
        or "PERMISSION_DENIED" in msg
        or "API_KEY_INVALID" in msg
        or "API KEY NOT VALID" in msg
        or "UNAUTHENTICATED" in msg
    )


class _GeminiKeyRotator:
    """Quản lý trạng thái (available / cooldown / disabled) và xoay vòng round-robin đa luồng."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._index = 0
        self._states: dict[str, dict[str, Any]] = {}
        self._last_synced_labels: tuple[str, ...] = ()

    def _sync_unlocked(self) -> list[tuple[str, str]]:
        keys = parse_configured_api_keys()
        pairs: list[tuple[str, str]] = []
        active_set = set(keys)

        for key in list(self._states.keys()):
            if key not in active_set:
                del self._states[key]
                _purge_clients_for_key(key)

        now = time.time()
        for idx, key in enumerate(keys):
            label = make_key_label(idx, key)
            state = self._states.get(key)
            if state is None:
                state = {
                    "label": label,
                    "status": KEY_STATUS_AVAILABLE,
                    "cooldown_until": None,
                }
                self._states[key] = state
            else:
                state["label"] = label
                if state["status"] == KEY_STATUS_COOLDOWN:
                    cd_until = state.get("cooldown_until")
                    if cd_until is None or cd_until <= now:
                        state["status"] = KEY_STATUS_AVAILABLE
                        state["cooldown_until"] = None
            pairs.append((key, label))

        labels_tuple = tuple(lbl for _, lbl in pairs)
        if labels_tuple != self._last_synced_labels:
            self._last_synced_labels = labels_tuple
            sync_key_labels(list(labels_tuple))

        return pairs

    def get_key_infos(self) -> list[dict[str, Any]]:
        with self._lock:
            pairs = self._sync_unlocked()
            now = time.time()
            infos: list[dict[str, Any]] = []
            for key, label in pairs:
                st = self._states[key]
                cd_until = st.get("cooldown_until")
                infos.append(
                    {
                        "label": label,
                        "status": st["status"],
                        "cooldown_until": cd_until,
                        "cooldown_remaining": max(0.0, cd_until - now)
                        if st["status"] == KEY_STATUS_COOLDOWN and cd_until
                        else 0.0,
                    }
                )
            return infos

    def acquire_key(self) -> tuple[str, str]:
        """Lấy (api_key, key_label) đang available tiếp theo theo vòng tròn round-robin."""
        with self._lock:
            pairs = self._sync_unlocked()
            n = len(pairs)
            now = time.time()

            for offset in range(n):
                idx = (self._index + offset) % n
                candidate_key, candidate_label = pairs[idx]
                st = self._states[candidate_key]
                if st["status"] == KEY_STATUS_AVAILABLE:
                    self._index = (idx + 1) % n
                    return candidate_key, candidate_label

            cooldown_waits = [
                max(0.0, float(self._states[k]["cooldown_until"]) - now)
                for k, _ in pairs
                if self._states[k]["status"] == KEY_STATUS_COOLDOWN
                and self._states[k].get("cooldown_until") is not None
            ]
            disabled_count = sum(
                1 for k, _ in pairs if self._states[k]["status"] == KEY_STATUS_DISABLED
            )

            if cooldown_waits:
                min_wait = min(cooldown_waits)
                raise AllKeysExhaustedError(
                    f"Tất cả {n} Google API Key đều đang tạm nghỉ do vượt hạn mức (cooldown). "
                    f"Key gần nhất sẽ sẵn sàng sau khoảng {min_wait:.1f} giây.",
                    wait_seconds=min_wait,
                )

            raise AllKeysExhaustedError(
                f"Toàn bộ {disabled_count}/{n} Google API Key đã bị vô hiệu hóa do lỗi xác thực (401/403). "
                "Vui lòng kiểm tra và cập nhật lại GOOGLE_API_KEYS trong tệp .env.",
                wait_seconds=0.0,
            )

    def mark_cooldown(self, api_key: str, cooldown_seconds: float | None = None) -> str:
        seconds = float(
            cooldown_seconds
            if cooldown_seconds is not None
            else config.GEMINI_KEY_COOLDOWN_SECONDS
        )
        with self._lock:
            pairs = self._sync_unlocked()
            label = next((lbl for k, lbl in pairs if k == api_key), make_key_label(0, api_key))
            st = self._states.setdefault(
                api_key,
                {"label": label, "status": KEY_STATUS_AVAILABLE, "cooldown_until": None},
            )
            if st["status"] != KEY_STATUS_DISABLED:
                until_ts = time.time() + seconds
                st["status"] = KEY_STATUS_COOLDOWN
                st["cooldown_until"] = until_ts
            else:
                until_ts = None

        _purge_clients_for_key(api_key)
        record_rate_limit_hit(label, cooldown_until=until_ts)
        logger.warning(
            "API key [%s] gặp giới hạn 429/RESOURCE_EXHAUSTED -> tạm nghỉ %.0fs và chuyển sang key khác.",
            label,
            seconds,
        )
        return label

    def mark_disabled(self, api_key: str, reason: str = "HTTP 401/403") -> str:
        with self._lock:
            pairs = self._sync_unlocked()
            label = next((lbl for k, lbl in pairs if k == api_key), make_key_label(0, api_key))
            st = self._states.setdefault(
                api_key,
                {"label": label, "status": KEY_STATUS_DISABLED, "cooldown_until": None},
            )
            st["status"] = KEY_STATUS_DISABLED
            st["cooldown_until"] = None

        _purge_clients_for_key(api_key)
        record_key_disabled(label, reason=reason)
        logger.warning(
            "CẢNH BÁO: API key [%s] bị từ chối xác thực (%s) -> đã đánh dấu DISABLED.",
            label,
            reason,
        )
        return label

    def min_cooldown_wait(self) -> float:
        with self._lock:
            pairs = self._sync_unlocked()
            now = time.time()
            for k, _ in pairs:
                if self._states[k]["status"] == KEY_STATUS_AVAILABLE:
                    return 0.0
            waits = [
                max(0.0, float(self._states[k]["cooldown_until"]) - now)
                for k, _ in pairs
                if self._states[k]["status"] == KEY_STATUS_COOLDOWN
                and self._states[k].get("cooldown_until") is not None
            ]
            return min(waits) if waits else 0.0


_ROTATOR = _GeminiKeyRotator()


def get_api_keys() -> list[str]:
    """Trả về danh sách API key hợp lệ từ cấu hình."""
    return parse_configured_api_keys()


def get_configured_key_infos() -> list[dict[str, Any]]:
    """Trả về thông tin nhãn và trạng thái của các API key (không chứa key thật)."""
    return _ROTATOR.get_key_infos()


def get_next_api_key() -> str:
    """Lấy API key đang available tiếp theo theo vòng tròn."""
    key, _ = _ROTATOR.acquire_key()
    return key


def mark_key_rate_limited(api_key: str, cooldown_seconds: float | None = None) -> None:
    """Đánh dấu key vào trạng thái cooldown khi gặp lỗi 429."""
    _ROTATOR.mark_cooldown(api_key, cooldown_seconds=cooldown_seconds)


def mark_key_disabled(api_key: str, reason: str = "HTTP 401/403") -> None:
    """Đánh dấu key vào trạng thái disabled khi gặp lỗi 401/403."""
    _ROTATOR.mark_disabled(api_key, reason=reason)


def get_wait_seconds_if_all_limited() -> float:
    """Trả về số giây chờ ngắn nhất nếu toàn bộ key đều đang cooldown."""
    return _ROTATOR.min_cooldown_wait()


def _max_attempts_for_pool() -> int:
    num_keys = len(parse_configured_api_keys())
    return max(num_keys, int(config.GEMINI_MAX_KEY_RETRIES))


class RotatingGoogleEmbeddings(GoogleGenerativeAIEmbeddings):
    """Client Embedding tự động xoay vòng API key, tái sử dụng kết nối và retry khi gặp 429."""

    fixed_api_key: str | None = None

    def _create_ephemeral_client(self, api_key: str) -> GoogleGenerativeAIEmbeddings:
        return GoogleGenerativeAIEmbeddings(
            model=self.model,
            task_type=self.task_type,
            google_api_key=api_key,
        )

    def _get_client(self, api_key: str) -> GoogleGenerativeAIEmbeddings:
        # Bỏ qua cache nếu đang chạy unit test mock _create_ephemeral_client
        if type(self)._create_ephemeral_client is not RotatingGoogleEmbeddings._create_ephemeral_client:
            return self._create_ephemeral_client(api_key)

        pool_key = ("emb", api_key, self.model, self.task_type)
        with _CLIENT_POOL_LOCK:
            client = _CLIENT_POOL.get(pool_key)
            if client is None:
                client = self._create_ephemeral_client(api_key)
                _CLIENT_POOL[pool_key] = client
            return client

    def _run_with_rotation(self, method_name: str, payload: Any, **kwargs: Any) -> Any:
        max_attempts = 1 if self.fixed_api_key else _max_attempts_for_pool()
        backoff = float(config.GEMINI_RETRY_BACKOFF_SECONDS)

        for attempt in range(1, max_attempts + 1):
            if self.fixed_api_key:
                key = self.fixed_api_key
                label = make_key_label(0, key)
            else:
                key, label = _ROTATOR.acquire_key()

            client = self._get_client(key)
            try:
                fn = getattr(client, method_name)
                result = fn(payload, **kwargs)
                record_api_call(label, call_type="embedding", count=1)
                return result
            except Exception as exc:
                if is_auth_error(exc):
                    _ROTATOR.mark_disabled(key, reason=str(exc)[:120])
                    if attempt < max_attempts and not self.fixed_api_key:
                        continue
                    raise AllKeysExhaustedError(
                        "Không thể gọi Gemini Embedding vì toàn bộ API key đều không hợp lệ hoặc bị từ chối quyền.",
                        wait_seconds=0.0,
                    ) from exc

                if is_rate_limit_error(exc):
                    _ROTATOR.mark_cooldown(key)
                    if attempt < max_attempts and not self.fixed_api_key:
                        if backoff > 0:
                            time.sleep(backoff)
                        continue
                    wait_sec = _ROTATOR.min_cooldown_wait()
                    raise AllKeysExhaustedError(
                        "Đã vượt giới hạn quota Gemini Embedding trên tất cả API key sau nhiều lần thử lại.",
                        wait_seconds=wait_sec,
                    ) from exc

                raise

        wait_sec = _ROTATOR.min_cooldown_wait()
        raise AllKeysExhaustedError(
            "Đã hết số lần thử xoay vòng API key cho Gemini Embedding.",
            wait_seconds=wait_sec,
        )

    def embed_documents(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return self._run_with_rotation("embed_documents", texts, **kwargs)

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return self._run_with_rotation("embed_query", text, **kwargs)


class RotatingChatGoogleGenerativeAI(Runnable[LanguageModelInput, BaseMessage]):
    """Client Chat Gemini hỗ trợ LCEL (invoke & stream), tái sử dụng kết nối và xoay vòng key."""

    def __init__(
        self,
        model: str = config.GEMINI_LLM_MODEL,
        temperature: float = 0.15,
        fixed_api_key: str | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.fixed_api_key = fixed_api_key

    def _create_ephemeral_client(self, api_key: str) -> ChatGoogleGenerativeAI:
        return ChatGoogleGenerativeAI(
            model=self.model,
            temperature=self.temperature,
            max_retries=1,
            google_api_key=api_key,
        )

    def _get_client(self, api_key: str) -> ChatGoogleGenerativeAI:
        if type(self)._create_ephemeral_client is not RotatingChatGoogleGenerativeAI._create_ephemeral_client:
            return self._create_ephemeral_client(api_key)

        pool_key = ("llm", api_key, self.model, self.temperature)
        with _CLIENT_POOL_LOCK:
            client = _CLIENT_POOL.get(pool_key)
            if client is None:
                client = self._create_ephemeral_client(api_key)
                _CLIENT_POOL[pool_key] = client
            return client

    def invoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> BaseMessage:
        max_attempts = 1 if self.fixed_api_key else _max_attempts_for_pool()
        backoff = float(globals()["config"].GEMINI_RETRY_BACKOFF_SECONDS)

        for attempt in range(1, max_attempts + 1):
            if self.fixed_api_key:
                key = self.fixed_api_key
                label = make_key_label(0, key)
            else:
                key, label = _ROTATOR.acquire_key()

            client = self._get_client(key)
            try:
                response = client.invoke(input, config=config, **kwargs)
                record_api_call(label, call_type="llm", count=1)
                return response
            except Exception as exc:
                if is_auth_error(exc):
                    _ROTATOR.mark_disabled(key, reason=str(exc)[:120])
                    if attempt < max_attempts and not self.fixed_api_key:
                        continue
                    raise AllKeysExhaustedError(
                        "Không thể gọi Gemini LLM vì toàn bộ API key đều không hợp lệ hoặc bị từ chối quyền.",
                        wait_seconds=0.0,
                    ) from exc

                if is_rate_limit_error(exc):
                    _ROTATOR.mark_cooldown(key)
                    if attempt < max_attempts and not self.fixed_api_key:
                        if backoff > 0:
                            time.sleep(backoff)
                        continue
                    wait_sec = _ROTATOR.min_cooldown_wait()
                    raise AllKeysExhaustedError(
                        "Đã vượt giới hạn quota Gemini LLM trên tất cả API key. Vui lòng thử lại sau ít phút.",
                        wait_seconds=wait_sec,
                    ) from exc

                raise

        wait_sec = _ROTATOR.min_cooldown_wait()
        raise AllKeysExhaustedError(
            "Đã hết số lần thử xoay vòng API key cho Gemini LLM.",
            wait_seconds=wait_sec,
        )

    def stream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[BaseMessage]:
        max_attempts = 1 if self.fixed_api_key else _max_attempts_for_pool()
        backoff = float(globals()["config"].GEMINI_RETRY_BACKOFF_SECONDS)

        for attempt in range(1, max_attempts + 1):
            if self.fixed_api_key:
                key = self.fixed_api_key
                label = make_key_label(0, key)
            else:
                key, label = _ROTATOR.acquire_key()

            client = self._get_client(key)
            yielded_any = False
            try:
                for chunk in client.stream(input, config=config, **kwargs):
                    if not yielded_any:
                        record_api_call(label, call_type="llm", count=1)
                        yielded_any = True
                    yield chunk
                return
            except Exception as exc:
                if yielded_any:
                    raise

                if is_auth_error(exc):
                    _ROTATOR.mark_disabled(key, reason=str(exc)[:120])
                    if attempt < max_attempts and not self.fixed_api_key:
                        continue
                    raise AllKeysExhaustedError(
                        "Không thể stream phản hồi từ Gemini vì toàn bộ API key đều bị vô hiệu hóa.",
                        wait_seconds=0.0,
                    ) from exc

                if is_rate_limit_error(exc):
                    _ROTATOR.mark_cooldown(key)
                    if attempt < max_attempts and not self.fixed_api_key:
                        if backoff > 0:
                            time.sleep(backoff)
                        continue
                    wait_sec = _ROTATOR.min_cooldown_wait()
                    raise AllKeysExhaustedError(
                        "Đã vượt giới hạn quota Gemini khi stream trên tất cả API key. Vui lòng thử lại sau.",
                        wait_seconds=wait_sec,
                    ) from exc

                raise

        wait_sec = _ROTATOR.min_cooldown_wait()
        raise AllKeysExhaustedError(
            "Đã hết số lần thử xoay vòng API key khi stream Gemini LLM.",
            wait_seconds=wait_sec,
        )


def get_embeddings(api_key: str | None = None) -> GoogleGenerativeAIEmbeddings:
    """Khởi tạo client Embedding Gemini đã tích hợp sẵn xoay vòng key và retry khi gặp 429."""
    pinned = api_key.strip() if (api_key and api_key.strip()) else None
    if pinned is None:
        parse_configured_api_keys()
        placeholder_key = "rotating-placeholder"
    else:
        placeholder_key = pinned

    return RotatingGoogleEmbeddings(
        model=config.GEMINI_EMBEDDING_MODEL,
        task_type="retrieval_document",
        google_api_key=placeholder_key,
        fixed_api_key=pinned,
    )


def get_llm(temperature: float = 0.15, api_key: str | None = None) -> Runnable:
    """Khởi tạo client Chat Gemini đã tích hợp sẵn xoay vòng key và retry khi gặp 429."""
    pinned = api_key.strip() if (api_key and api_key.strip()) else None
    if pinned is None:
        parse_configured_api_keys()

    return RotatingChatGoogleGenerativeAI(
        model=config.GEMINI_LLM_MODEL,
        temperature=temperature,
        fixed_api_key=pinned,
    )