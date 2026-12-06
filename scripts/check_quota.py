import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.models import get_api_keys, get_wait_seconds_if_all_limited
from src.common.quota_tracker import get_quota_status


def main() -> None:
    try:
        num_keys = len(get_api_keys())
    except Exception:
        num_keys = 1

    status = get_quota_status(num_keys=num_keys)
    wait_sec = get_wait_seconds_if_all_limited()

    print("=" * 52)
    print(f"📊 THỐNG KÊ QUOTA GEMINI API ({status['date']})")
    print("=" * 52)
    print(f"🔑 Số lượng API Key hoạt động : {status['num_keys']} key")
    print(
        f"💬 Lượt hỏi đáp (LLM)         : {status['llm_used']} / {status['llm_limit']} "
        f"(Còn lại: {status['llm_remaining']})"
    )
    print(
        f"🧬 Lượt nhúng (Embedding)     : {status['embedding_used']} / {status['embedding_limit']} "
        f"(Còn lại: {status['embedding_remaining']})"
    )
    print(f"⚡ Tốc độ hiện tại (RPM)      : {status['current_rpm']} / {status['rpm_limit']} req/phút")
    print(f"⏳ Số lần chạm 429 hôm nay    : {status['rate_limited_hits']}")
    if wait_sec > 0:
        print(f"⚠️ Trạng thái                 : Đang tạm nghỉ ({wait_sec:.1f}s nữa sẵn sàng)")
    else:
        print("✅ Trạng thái                 : Sẵn sàng phục vụ")
    print("=" * 52)


if __name__ == "__main__":
    main()