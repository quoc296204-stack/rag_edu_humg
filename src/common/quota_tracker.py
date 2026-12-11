import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Iterator

import config

QUOTA_FILE: Path = getattr(
    config,
    "QUOTA_USAGE_FILE",
    Path(__file__).resolve().parent.parent.parent / "data" / "quota_usage.json",
)

_TRACKER_LOCK = threading.Lock()


def _get_today_str() -> str:
    return str(date.today())


def _default_key_entry() -> dict:
    return {
        "status": "available",
        "cooldown_until": None,
        "disabled_reason": None,
        "llm_rpd": 0,
        "embedding_rpd": 0,
        "rate_limited_hits": 0,
        "llm_timestamps": [],
        "embedding_timestamps": [],
    }


def _default_state(today_str: str) -> dict:
    return {
        "date": today_str,
        "keys": {},
    }


@contextmanager
def _interprocess_file_lock(target_file: Path) -> Iterator[None]:
    """Khóa tệp liên tiến trình (Windows & Linux/macOS) tránh xung đột ghi đồng thời."""
    target_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target_file.parent / f"{target_file.name}.lock"
    fh = open(lock_path, "a+", encoding="utf-8")
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            for _ in range(100):
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    time.sleep(0.01)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            locked = True
        yield
    finally:
        try:
            if locked:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def _normalize_key_entry(raw_entry: dict | None, now: float) -> dict:
    entry = _default_key_entry()
    if isinstance(raw_entry, dict):
        entry.update(raw_entry)

    entry["llm_rpd"] = int(entry.get("llm_rpd", 0))
    entry["embedding_rpd"] = int(entry.get("embedding_rpd", 0))
    entry["rate_limited_hits"] = int(entry.get("rate_limited_hits", 0))
    entry["llm_timestamps"] = [
        float(t) for t in entry.get("llm_timestamps", []) if now - float(t) < 60.0
    ]
    entry["embedding_timestamps"] = [
        float(t) for t in entry.get("embedding_timestamps", []) if now - float(t) < 60.0
    ]

    status = entry.get("status", "available")
    cooldown_until = entry.get("cooldown_until")
    if status == "cooldown":
        if cooldown_until is None or float(cooldown_until) <= now:
            entry["status"] = "available"
            entry["cooldown_until"] = None
        else:
            entry["cooldown_until"] = float(cooldown_until)
    elif status not in {"available", "disabled"}:
        entry["status"] = "available"
        entry["cooldown_until"] = None

    return entry


def _load_data_unlocked() -> dict:
    today_str = _get_today_str()
    now = time.time()

    if QUOTA_FILE.exists():
        try:
            raw = json.loads(QUOTA_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                saved_date = raw.get("date")
                raw_keys = raw.get("keys") if isinstance(raw.get("keys"), dict) else {}

                if saved_date == today_str:
                    keys_state = {
                        str(label): _normalize_key_entry(info, now)
                        for label, info in raw_keys.items()
                    }
                    return {"date": today_str, "keys": keys_state}

                reset_keys: dict[str, dict] = {}
                for label, info in raw_keys.items():
                    fresh = _default_key_entry()
                    if isinstance(info, dict):
                        prev_status = info.get("status")
                        cooldown_until = info.get("cooldown_until")
                        if prev_status == "disabled":
                            fresh["status"] = "disabled"
                            fresh["disabled_reason"] = info.get("disabled_reason")
                        elif prev_status == "cooldown" and cooldown_until and float(cooldown_until) > now:
                            fresh["status"] = "cooldown"
                            fresh["cooldown_until"] = float(cooldown_until)
                    reset_keys[str(label)] = fresh
                return {"date": today_str, "keys": reset_keys}
        except Exception:
            pass

    return _default_state(today_str)


def _save_data_unlocked(data: dict) -> None:
    """Ghi nguyên tử qua tệp tạm + os.replace (không gọi fsync để tránh nghẽn I/O Windows)."""
    QUOTA_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = QUOTA_FILE.parent / f".{QUOTA_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    payload = json.dumps(data, indent=2, ensure_ascii=False)

    with open(tmp_file, "w", encoding="utf-8") as f:
        f.write(payload)

    for attempt in range(5):
        try:
            os.replace(tmp_file, QUOTA_FILE)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.01)


def sync_key_labels(key_labels: list[str]) -> None:
    """Đồng bộ danh sách nhãn key hiện tại vào tệp quota (chỉ lưu nhãn, không lưu key thật)."""
    if not key_labels:
        return
    with _TRACKER_LOCK, _interprocess_file_lock(QUOTA_FILE):
        data = _load_data_unlocked()
        now = time.time()
        synced: dict[str, dict] = {}
        for label in key_labels:
            existing = data["keys"].get(label)
            synced[label] = _normalize_key_entry(existing, now)
        data["keys"] = synced
        _save_data_unlocked(data)


def record_api_call(key_label: str, call_type: str = "llm", count: int = 1) -> None:
    """Ghi nhận lượt gọi API thành công theo nhãn key ('llm' hoặc 'embedding')."""
    if count <= 0 or not key_label:
        return
    with _TRACKER_LOCK, _interprocess_file_lock(QUOTA_FILE):
        data = _load_data_unlocked()
        now = time.time()
        entry = _normalize_key_entry(data["keys"].get(key_label), now)

        if entry["status"] == "cooldown":
            entry["status"] = "available"
            entry["cooldown_until"] = None

        if call_type == "llm":
            entry["llm_timestamps"].extend([now] * count)
            entry["llm_rpd"] += count
        elif call_type == "embedding":
            entry["embedding_timestamps"].extend([now] * count)
            entry["embedding_rpd"] += count

        data["keys"][key_label] = entry
        _save_data_unlocked(data)


def record_rate_limit_hit(key_label: str, cooldown_until: float | None = None) -> None:
    """Đánh dấu nhãn key bị 429 / RESOURCE_EXHAUSTED và lưu thời điểm hết cooldown."""
    if not key_label:
        return
    with _TRACKER_LOCK, _interprocess_file_lock(QUOTA_FILE):
        data = _load_data_unlocked()
        now = time.time()
        entry = _normalize_key_entry(data["keys"].get(key_label), now)
        entry["rate_limited_hits"] += 1
        if entry["status"] != "disabled":
            entry["status"] = "cooldown"
            entry["cooldown_until"] = (
                float(cooldown_until)
                if cooldown_until is not None
                else now + float(config.GEMINI_KEY_COOLDOWN_SECONDS)
            )
        data["keys"][key_label] = entry
        _save_data_unlocked(data)


def record_key_disabled(key_label: str, reason: str = "HTTP 401/403") -> None:
    """Đánh dấu nhãn key bị vô hiệu hóa do lỗi xác thực 401/403."""
    if not key_label:
        return
    with _TRACKER_LOCK, _interprocess_file_lock(QUOTA_FILE):
        data = _load_data_unlocked()
        now = time.time()
        entry = _normalize_key_entry(data["keys"].get(key_label), now)
        entry["status"] = "disabled"
        entry["cooldown_until"] = None
        entry["disabled_reason"] = reason
        data["keys"][key_label] = entry
        _save_data_unlocked(data)


def get_all_keys_quota_status(key_labels: list[str] | None = None) -> dict:
    """Trả về thống kê chi tiết RPM/RPD và trạng thái từng nhãn key."""
    llm_rpm_limit = int(config.GEMINI_LLM_RPM_LIMIT)
    llm_rpd_limit = int(config.GEMINI_LLM_RPD_LIMIT)
    emb_rpm_limit = int(config.GEMINI_EMBEDDING_RPM_LIMIT)
    emb_rpd_limit = int(config.GEMINI_EMBEDDING_RPD_LIMIT)

    with _TRACKER_LOCK, _interprocess_file_lock(QUOTA_FILE):
        data = _load_data_unlocked()
        now = time.time()
        stored_keys = data.get("keys", {})
        target_labels = key_labels if key_labels is not None else list(stored_keys.keys())

        per_key: list[dict] = []
        for label in target_labels:
            entry = _normalize_key_entry(stored_keys.get(label), now)
            cooldown_until = entry.get("cooldown_until")
            cooldown_remaining = (
                max(0.0, float(cooldown_until) - now)
                if entry["status"] == "cooldown" and cooldown_until is not None
                else 0.0
            )
            per_key.append(
                {
                    "label": label,
                    "status": entry["status"],
                    "cooldown_until": cooldown_until,
                    "cooldown_remaining": cooldown_remaining,
                    "disabled_reason": entry.get("disabled_reason"),
                    "llm_rpm": len(entry["llm_timestamps"]),
                    "llm_rpm_limit": llm_rpm_limit,
                    "llm_rpd": entry["llm_rpd"],
                    "llm_rpd_limit": llm_rpd_limit,
                    "embedding_rpm": len(entry["embedding_timestamps"]),
                    "embedding_rpm_limit": emb_rpm_limit,
                    "embedding_rpd": entry["embedding_rpd"],
                    "embedding_rpd_limit": emb_rpd_limit,
                    "rate_limited_hits": entry["rate_limited_hits"],
                }
            )

    active_count = max(1, sum(1 for k in per_key if k["status"] != "disabled") or len(per_key))
    return {
        "date": data["date"],
        "num_keys": len(per_key),
        "active_keys": sum(1 for k in per_key if k["status"] != "disabled"),
        "keys": per_key,
        "total_llm_rpd": sum(k["llm_rpd"] for k in per_key),
        "total_llm_rpd_limit": llm_rpd_limit * active_count,
        "total_embedding_rpd": sum(k["embedding_rpd"] for k in per_key),
        "total_embedding_rpd_limit": emb_rpd_limit * active_count,
        "total_llm_rpm": sum(k["llm_rpm"] for k in per_key),
        "total_llm_rpm_limit": llm_rpm_limit * active_count,
        "total_embedding_rpm": sum(k["embedding_rpm"] for k in per_key),
        "total_embedding_rpm_limit": emb_rpm_limit * active_count,
        "total_rate_limited_hits": sum(k["rate_limited_hits"] for k in per_key),
    }


def get_quota_status(num_keys: int = 1) -> dict:
    """Hàm tương thích ngược trả về thống kê tổng hợp quota trong ngày."""
    summary = get_all_keys_quota_status()
    safe_keys = max(1, summary["num_keys"] or num_keys)
    llm_used = summary["total_llm_rpd"]
    llm_limit = int(config.GEMINI_LLM_RPD_LIMIT) * safe_keys
    emb_used = summary["total_embedding_rpd"]
    emb_limit = int(config.GEMINI_EMBEDDING_RPD_LIMIT) * safe_keys
    rpm_limit = int(config.GEMINI_LLM_RPM_LIMIT) * safe_keys
    current_rpm = max(summary["total_llm_rpm"], summary["total_embedding_rpm"])

    return {
        "date": summary["date"],
        "num_keys": safe_keys,
        "llm_used": llm_used,
        "llm_limit": llm_limit,
        "llm_remaining": max(0, llm_limit - llm_used),
        "embedding_used": emb_used,
        "embedding_limit": emb_limit,
        "embedding_remaining": max(0, emb_limit - emb_used),
        "current_rpm": current_rpm,
        "rpm_limit": rpm_limit,
        "rate_limited_hits": summary["total_rate_limited_hits"],
    }