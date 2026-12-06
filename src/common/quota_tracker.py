import json
import threading
import time
from datetime import date
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
QUOTA_FILE = ROOT_DIR / "data" / "quota_usage.json"

# Hạn mức tham chiếu gói Free Tier trên MỖI API Key (tự nhân với tổng số key)
PER_KEY_DAILY_LIMITS = {
    "llm": 250,         # RPD của Gemini Flash
    "embedding": 1500,  # RPD của Gemini Embedding
}
PER_KEY_RPM_LIMIT = 15  # RPM tham chiếu trên mỗi key

_TRACKER_LOCK = threading.Lock()


def _default_state(today_str: str) -> dict:
    return {
        "date": today_str,
        "llm_calls": 0,
        "embedding_calls": 0,
        "rate_limited_hits": 0,
        "timestamps": [],
    }


def _load_data_unlocked() -> dict:
    today_str = str(date.today())
    if QUOTA_FILE.exists():
        try:
            data = json.loads(QUOTA_FILE.read_text(encoding="utf-8"))
            if data.get("date") == today_str:
                base = _default_state(today_str)
                base.update(data)
                return base
        except Exception:
            pass
    return _default_state(today_str)


def _save_data_unlocked(data: dict) -> None:
    QUOTA_FILE.parent.mkdir(parents=True, exist_ok=True)
    QUOTA_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def record_api_call(call_type: str = "llm", count: int = 1) -> None:
    """Ghi nhận mỗi lần gọi API thành công ('llm' hoặc 'embedding')."""
    if count <= 0:
        return
    with _TRACKER_LOCK:
        data = _load_data_unlocked()
        now = time.time()
        data["timestamps"] = [t for t in data.get("timestamps", []) if now - t < 60]
        data["timestamps"].extend([now] * count)

        if call_type == "llm":
            data["llm_calls"] = int(data.get("llm_calls", 0)) + count
        elif call_type == "embedding":
            data["embedding_calls"] = int(data.get("embedding_calls", 0)) + count

        _save_data_unlocked(data)


def record_rate_limit_hit() -> None:
    """Ghi nhận số lần chạm lỗi 429 (Resource Exhausted) trong ngày."""
    with _TRACKER_LOCK:
        data = _load_data_unlocked()
        data["rate_limited_hits"] = int(data.get("rate_limited_hits", 0)) + 1
        _save_data_unlocked(data)


def get_quota_status(num_keys: int = 1) -> dict:
    """Trả về thống kê lượt dùng trong ngày, số lượt còn lại và RPM hiện tại."""
    safe_keys = max(1, num_keys)
    with _TRACKER_LOCK:
        data = _load_data_unlocked()
        now = time.time()
        rpm = len([t for t in data.get("timestamps", []) if now - t < 60])

    llm_used = int(data.get("llm_calls", 0))
    llm_limit = PER_KEY_DAILY_LIMITS["llm"] * safe_keys
    emb_used = int(data.get("embedding_calls", 0))
    emb_limit = PER_KEY_DAILY_LIMITS["embedding"] * safe_keys
    rpm_limit = PER_KEY_RPM_LIMIT * safe_keys

    return {
        "date": data["date"],
        "num_keys": safe_keys,
        "llm_used": llm_used,
        "llm_limit": llm_limit,
        "llm_remaining": max(0, llm_limit - llm_used),
        "embedding_used": emb_used,
        "embedding_limit": emb_limit,
        "embedding_remaining": max(0, emb_limit - emb_used),
        "current_rpm": rpm,
        "rpm_limit": rpm_limit,
        "rate_limited_hits": int(data.get("rate_limited_hits", 0)),
    }